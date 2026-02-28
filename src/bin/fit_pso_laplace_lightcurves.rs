
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use argmin::core::{Executor, State};
use argmin::solver::particleswarm::ParticleSwarm;
use rayon::prelude::*;

use lightcurve_fiting::laplace_approx::{laplace_stds, param_lbfgs_refine};
use lightcurve_fiting::lightcurve_common::{detect_flux_zeropoint};
use lightcurve_fiting::models::{ParametricModel, eval_model_batch};
use lightcurve_fiting::pso::{PsoCost, pso_bounds, pso_model_select, profile_t0_search};
use lightcurve_fiting::svi::{BandFitData, fit_amplitude_only, posterior_predict};
use lightcurve_fiting::plotting::{BandPlot, plot_results, plot_results_violin};
use lightcurve_fiting::approx_helper::{median_f64, flux_to_mag, read_lightcurve};


// ---------------------------------------------------------------------------
// Main processing
// ---------------------------------------------------------------------------

pub struct PSOLaplaceBandFitOutput {
    pub object: String,
    pub band: String,
    pub model: ParametricModel,
    pub pso_params: Vec<f64>,
    pub laplace_log_sigma: Vec<f64>,
    pub pso_nll: f64,
    pub pso_time_s: f64,
    pub laplace_time_s: f64,
    pub n_obs: usize,
    /// Reduced chi² in magnitude space: sum((mag_obs - mag_pred)² / mag_err²) / N
    pub mag_chi2: f64,
}

/// Fit a single file. Returns per-band results and optionally generates plots.
fn process_file(
    input_path: &str,
    output_dir: &Path,
    do_plot: bool,
    do_plot_violin: bool,
    force_model: Option<ParametricModel>,
    snr_threshold: f64,
    profile_t0: bool,
) -> Result<Vec<PSOLaplaceBandFitOutput>, Box<dyn std::error::Error>> {
    let object_name = input_path
        .split('/')
        .last()
        .unwrap_or("unknown")
        .trim_end_matches(".csv");

    let zp = detect_flux_zeropoint(input_path);
    let bands_raw = read_lightcurve(input_path)?;
    if bands_raw.is_empty() {
        return Ok(vec![]);
    }

    // Prepare per-band data
    let mut band_entries: Vec<(String, BandFitData, Vec<f64>)> = Vec::new();
    for (band_name, (times, fluxes, flux_errs)) in bands_raw.iter() {
        if fluxes.is_empty() {
            continue;
        }
        let peak_flux = fluxes.iter().cloned().fold(f64::MIN, f64::max);
        if peak_flux <= 0.0 {
            continue;
        }
        let normalized_flux: Vec<f64> = fluxes.iter().map(|f| f / peak_flux).collect();
        let normalized_err: Vec<f64> = flux_errs.iter().map(|e| e / peak_flux).collect();

        // Flag upper limits: SNR < threshold in the original (un-normalized) flux
        let is_upper: Vec<bool> = fluxes.iter().zip(flux_errs.iter())
            .map(|(f, e)| *e > 0.0 && (*f / *e) < snr_threshold)
            .collect();
        // Upper limit ceiling = threshold*sigma (normalized)
        let upper_flux: Vec<f64> = flux_errs.iter()
            .map(|e| snr_threshold * e / peak_flux)
            .collect();

        let mut frac_noises: Vec<f64> = normalized_flux
            .iter()
            .zip(normalized_err.iter())
            .filter_map(|(f, e)| if *f > 0.0 { Some(e / f) } else { None })
            .collect();
        let noise_frac_median = median_f64(&mut frac_noises).unwrap_or(0.0);

        let mags_obs: Vec<f64> = fluxes.iter().map(|f| flux_to_mag(*f, zp)).collect();

        let fit_data = BandFitData {
            times: times.clone(),
            flux: normalized_flux,
            flux_err: normalized_err,
            is_upper,
            upper_flux,
            noise_frac_median,
            peak_flux_obs: peak_flux,
        };

        band_entries.push((band_name.clone(), fit_data, mags_obs));
    }

    band_entries.sort_by(|a, b| b.1.times.len().cmp(&a.1.times.len()));

    // Build time grid (for plots)
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for (_, data, _) in &band_entries {
        for &t in &data.times {
            t_min = t_min.min(t);
            t_max = t_max.max(t);
        }
    }
    let n_pred = 200;
    let duration = (t_max - t_min).max(1.0);
    let times_pred: Vec<f64> = (0..n_pred)
        .map(|i| t_min + (i as f64) * duration / (n_pred - 1) as f64)
        .collect();

    let mut band_plots: Vec<BandPlot> = Vec::new();
    let mut results: Vec<PSOLaplaceBandFitOutput> = Vec::new();

    // Force all bands to follow same model as densest band, and use densest band as a reference for other bands
    let mut current_force_model = force_model;
    let max_band_length: f64 = band_entries[0].1.times.len() as f64;
    
    let mut reference_params: Option<Vec<f64>> = None;
    let mut reference_log_sigma: Option<Vec<f64>> = None;
    for (band_idx, (band_name, data, mags_obs)) in band_entries.iter().enumerate() {
        let fit_start = Instant::now();
        let band_length = data.times.len() as f64;

        // The sparser a band is, the less we want it to deviate from reference
        let restrict_fac = (band_length / max_band_length).sqrt() * band_length / 20.0;

        // Step 1: PSO model selection (cascade or forced model)
        let (pso_model, pso_params, pso_nll, log_sigma): (ParametricModel, Vec<f64>, f64, Option<Vec<f64>>) 
        = if let Some(forced) = current_force_model {
            let n_dof = (band_length - forced.n_params() as f64).max(0.0);

            // If band is sparse and we have a reference fit
            if let Some(reference) = &reference_params && n_dof < 2.0 && forced != ParametricModel::MetzgerKN {
                let ref_ls = reference_log_sigma.as_deref().unwrap_or(&[]);
                let result = fit_amplitude_only(forced, reference, ref_ls, data);
                (forced, result.mu, result.nll, Some(result.log_sigma))
            } else {
                // Run PSO for just the forced model
                let (lower, upper) = pso_bounds(forced, reference_params.as_deref(), restrict_fac);
                let problem = PsoCost::new(
                    &data.times,
                    &data.flux,
                    &data.flux_err,
                    &data.is_upper,
                    &data.upper_flux,
                    forced,
                );
                let solver = ParticleSwarm::new((lower, upper), 200);
                match Executor::new(problem, solver)
                    .configure(|state| state.max_iters(300))
                    .run()
                {
                    Ok(res) => {
                        let chi2 = res.state().get_cost();
                        let params = res.state().get_best_param().unwrap().position.clone();
                        (forced, params, chi2, None)
                    }
                    Err(_) => (forced, vec![], f64::INFINITY, None),
                }
            } 
        } else {
            let (pso_model, pso_params, pso_nll) = pso_model_select(data);

            current_force_model = Some(pso_model);

            (pso_model, pso_params, pso_nll, None)
        };

        let pso_time = fit_start.elapsed().as_secs_f64();

        // Skip band if PSO failed to find any valid params
        if pso_params.is_empty() {
            eprintln!("  [{}] PSO returned no params, skipping band", band_name);
            continue;
        }

        // Laplace approximation for uncertainty in parameters
        let laplace_start = Instant::now();
        let (pso_params, pso_nll, log_laplace_sigmas) = if let Some(from_reference) = log_sigma {
            (pso_params, pso_nll, from_reference)
        } else {
            let (lbfgs_params, lbfgs_nll) = param_lbfgs_refine(
                &pso_params,
                &data.times,
                &data.flux,
                &data.flux_err,
                &data.is_upper,
                pso_model,
            );

            let laplace_sigmas = laplace_stds(
                &lbfgs_params,
                &data.times,
                &data.flux,
                &data.flux_err,
                &data.is_upper,
                pso_model,
            ).iter()
            .map(|s| s.ln().clamp(-6.0, 2.0))
            .collect();

            (lbfgs_params, lbfgs_nll, laplace_sigmas)
        };


        let laplace_time_s = laplace_start.elapsed().as_secs_f64();

        // Step 1b: Profile t0 grid search (reference band only)
        let (pso_params, pso_nll) = if profile_t0 && band_idx == 0 {
            profile_t0_search(data, pso_model, &pso_params, pso_nll, restrict_fac)
        } else {
            (pso_params, pso_nll)
        };

        // Update reference quantities if we are in densesnt band
        if band_idx == 0 {
            reference_log_sigma = Some(log_laplace_sigmas.clone());
            reference_params = Some(pso_params.clone());
        }   

        // Compute reduced chi² in magnitude space using SVI posterior mean
        let mut mag_chi2_sum = 0.0;
        let mut mag_chi2_n = 0usize;
        let pso_preds = eval_model_batch(pso_model, &pso_params, &data.times);
        for i in 0..data.times.len() {
            if data.is_upper[i] { continue; }
            let pred_flux = pso_preds[i] * data.peak_flux_obs;
            if pred_flux > 0.0 && data.flux[i] > 0.0 {
                let mag_pred = flux_to_mag(pred_flux, zp);
                let mag_obs = flux_to_mag(data.flux[i] * data.peak_flux_obs, zp);
                let mag_err = 1.0857 * data.flux_err[i] / data.flux[i];
                if mag_err > 0.0 {
                    let residual = mag_obs - mag_pred;
                    mag_chi2_sum += residual * residual / (mag_err * mag_err);
                    mag_chi2_n += 1;
                }
            }
        }
    
        let mag_chi2 = if mag_chi2_n > 0 { mag_chi2_sum / mag_chi2_n as f64 } else { f64::NAN };

        if do_plot || do_plot_violin {
            let pred = posterior_predict(pso_model, &pso_params, &log_laplace_sigmas, &times_pred, data.peak_flux_obs, 5000, zp);
            let mag_errors: Vec<f64> = data
                .flux_err
                .iter()
                .zip(data.flux.iter())
                .map(|(err, flux)| if *flux > 0.0 { 1.0857 * err / flux } else { 0.1 })
                .collect();
            let legend_label = format!(
                "{} PSO-{} (NLL={:.2}; N={})",
                band_name, pso_model.name(), pso_nll, data.times.len()
            );

            let pso_flux_norms = eval_model_batch(pso_model, &pso_params, &times_pred);
            let pso_mags: Vec<f64> = pso_flux_norms.iter()
                .map(|&f| flux_to_mag((f * data.peak_flux_obs).max(1e-12), zp))
                .collect();

            band_plots.push(BandPlot {
                times_obs: data.times.clone(),
                mags_obs: mags_obs.clone(),
                mag_errors,
                pred,
                pso_mags,
                label: band_name.clone(),
                legend_label,
            });
        }

        results.push(PSOLaplaceBandFitOutput {
            object: object_name.to_string(),
            band: band_name.clone(),
            model: pso_model,
            pso_params: pso_params,
            laplace_log_sigma: log_laplace_sigmas, 
            pso_nll,
            pso_time_s: pso_time,
            laplace_time_s: laplace_time_s,
            n_obs: data.times.len(),
            mag_chi2,
        });
    }

    // Write per-object CSV
    let mut csv_rows = Vec::new();
    for r in &results {
        let param_names = r.model.param_names();
        for (i, name) in param_names.iter().enumerate() {
            let sigma = r.laplace_log_sigma[i].exp();
            csv_rows.push(format!(
                "{},{},{},{},{:.6},{:.6},{:.6},{:.4}",
                r.object, r.band, r.model.name(), name,
                r.pso_params[i], sigma, r.pso_nll, r.mag_chi2,
            ));
        }
    }
    let csv_path = output_dir.join(format!("{}_pso_laplace_params.csv", object_name));
    let mut csv_content =
        String::from("object,band,model,param,pso_value,laplace_std,pso_nll,mag_chi2\n");
    for row in &csv_rows {
        csv_content.push_str(row);
        csv_content.push('\n');
    }
    fs::write(&csv_path, csv_content)?;

    if !band_plots.is_empty() {
        if do_plot {
            let output_path = output_dir.join(format!("{}.png", object_name));
            plot_results(&band_plots, &output_path, object_name)?;
        }

        if do_plot_violin {
            let output_path_violin = output_dir.join(format!("{}_violin.png", object_name));
            plot_results_violin(&band_plots, &output_path_violin, object_name)?;
        }
    }
    Ok(results)
}


fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    
    let do_plot = !args.iter().any(|a| a == "--no-plot");
    let do_plot_violin = args.iter().any(|a| a == "--plot_piano");
    let verbose = !args.iter().any(|a| a == "--quiet");

    // Parse --snr-threshold=3.0 (SNR below which points are treated as upper limits)
    let snr_threshold: f64 = args.iter()
        .find_map(|a| a.strip_prefix("--snr-threshold=").and_then(|v| v.parse().ok()))
        .unwrap_or(3.0);

    // Parse --profile-t0 (grid search for better t0 on reference band)
    let profile_t0 = args.iter().any(|a| a == "--profile-t0");

    // Parse --force-model=Tde (skip PSO cascade, use this model for all bands)
    let force_model: Option<ParametricModel> = args.iter()
        .find_map(|a| a.strip_prefix("--force-model="))
        .and_then(|name| match name {
            "Bazin" => Some(ParametricModel::Bazin),
            "Villar" => Some(ParametricModel::Villar),
            "MetzgerKN" => Some(ParametricModel::MetzgerKN),
            "Tde" => Some(ParametricModel::Tde),
            "Arnett" => Some(ParametricModel::Arnett),
            "Magnetar" => Some(ParametricModel::Magnetar),
            "ShockCooling" => Some(ParametricModel::ShockCooling),
            "Afterglow" => Some(ParametricModel::Afterglow),
            _ => None,
        });

    let mut targets: Vec<String> = Vec::new();
    for arg in args.iter().skip(1) {
        if arg.starts_with("--") { continue; }
        if arg.ends_with(".csv") {
            targets.push(arg.clone());
        } else if Path::new(arg).is_dir() {
            // Scan directory for CSV files
            if let Ok(entries) = fs::read_dir(arg) {
                for entry in entries {
                    if let Ok(entry) = entry {
                        let path = entry.path();
                        if path.extension().and_then(|s| s.to_str()) == Some("csv") {
                            if let Some(s) = path.to_str() {
                                targets.push(s.to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    if targets.is_empty() {
        let dir = Path::new("lightcurves_csv");
        if !dir.exists() {
            eprintln!("Usage: fit_pso_laplace_lightcurves [--no-plot] [--quiet] [file.csv ... | dir]");
            eprintln!("  With no files, processes all CSVs in lightcurves_csv/");
            std::process::exit(1);
        }
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("csv") {
                if let Some(s) = path.to_str() {
                    targets.push(s.to_string());
                }
            }
        }
        if targets.is_empty() {
            eprintln!("No CSVs found in lightcurves_csv");
            std::process::exit(1);
        }
        targets.sort();
    }

    let output_dir = Path::new("pso_laplace_plots");
    fs::create_dir_all(output_dir)?;

    let progress = AtomicUsize::new(0);
    let n_targets = targets.len();

    let total_start = Instant::now();
    let file_results: Vec<(String, Result<Vec<PSOLaplaceBandFitOutput>, String>)> = targets
        .par_iter()
        .map(|t| {
            let result = process_file(
                t, output_dir, do_plot, do_plot_violin, force_model, snr_threshold, profile_t0,
            );
            let done = progress.fetch_add(1, Ordering::Relaxed) + 1;
            if verbose {
                eprint!("\r[{}/{}] {}", done, n_targets, t);
            }
            (t.clone(), result.map_err(|e| e.to_string()))
        })
        .collect();

    let total_elapsed = total_start.elapsed().as_secs_f64();
    if verbose {
        eprintln!();
    }

    let mut all_results: Vec<PSOLaplaceBandFitOutput> = Vec::new();
    let mut n_success = 0usize;
    let mut n_bands_total = 0usize;
    let mut total_pso_time = 0.0f64;
    let mut total_laplace_time = 0.0f64;

    for (t, result) in file_results {
        match result {
            Ok(band_results) => {
                if !band_results.is_empty() {
                    n_success += 1;
                }
                for r in &band_results {
                    total_pso_time += r.pso_time_s;
                    total_laplace_time += r.laplace_time_s;
                    n_bands_total += 1;
                }
                all_results.extend(band_results);
            }
            Err(e) => {
                if verbose {
                    eprintln!("Error processing {}: {}", t, e);
                }
            }
        }
    }

    // Write global CSV
    let global_csv_path = output_dir.join("all_pso_laplace_params.csv");
    let mut csv = String::from(
        "object,band,model,param,pso_value,laplace_std,pso_nll,mag_chi2\n",
    );
    for r in &all_results {
        let names = r.model.param_names();
        for (i, name) in names.iter().enumerate() {
            let sigma = r.laplace_log_sigma[i].exp();
            csv.push_str(&format!(
                "{},{},{},{},{:.6},{:.6},{:.6},{:.4}\n",
                r.object, r.band, r.model.name(), name,
                r.pso_params[i], sigma, r.pso_nll, r.mag_chi2,
            ));
        }
    }
    fs::write(&global_csv_path, csv)?;

    // Throughput analysis
    println!("\n=== Throughput Analysis ===");
    println!("  Objects processed: {}/{}", n_success, targets.len());
    println!("  Bands fitted:     {}", n_bands_total);
    println!();
    println!("  Total wall time:   {:.2}s", total_elapsed);
    println!("  PSO time (sum):    {:.2}s", total_pso_time);
    println!("  Laplace time (sum):    {:.2}s", total_laplace_time);
    println!("  Fit time (sum):    {:.2}s  (PSO+Laplace, excludes I/O and plotting)", total_pso_time + total_laplace_time);
    println!();
    if n_success > 0 {
        let fit_time = total_pso_time + total_laplace_time;
        println!("  Objects/sec (wall):   {:.1}", n_success as f64 / total_elapsed);
        println!("  Objects/sec (fit):    {:.1}", n_success as f64 / fit_time);
        println!("  Bands/sec (fit):      {:.1}", n_bands_total as f64 / fit_time);
        println!("  Avg PSO/band:         {:.4}s", total_pso_time / n_bands_total as f64);
        println!("  Avg Laplace/band:         {:.4}s", total_laplace_time / n_bands_total as f64);
        println!("  Avg total/band:       {:.4}s", fit_time / n_bands_total as f64);
    }
    println!();
    println!("  Global CSV: {}", global_csv_path.display());

    Ok(())
}
