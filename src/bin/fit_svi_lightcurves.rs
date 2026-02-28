
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use argmin::core::{Executor, State};
use argmin::solver::particleswarm::ParticleSwarm;
use rayon::prelude::*;

use lightcurve_fiting::lightcurve_common::{detect_flux_zeropoint};
use lightcurve_fiting::models::{ParametricModel, eval_model_batch};
use lightcurve_fiting::pso::{PsoCost, pso_bounds, pso_model_select, profile_t0_search};
use lightcurve_fiting::svi::{BandFitData, SVIBandFitOutput, fit_amplitude_only, posterior_predict, profile_t0_refine, svi_fit};
use lightcurve_fiting::plotting::{BandPlot, plot_results, plot_results_violin, plot_comparison};
use lightcurve_fiting::approx_helper::{median_f64, flux_to_mag, read_lightcurve};
// ---------------------------------------------------------------------------
// Main processing
// ---------------------------------------------------------------------------

/// Fit a single file. Returns per-band results and optionally generates plots.
fn process_file(
    input_path: &str,
    output_dir: &Path,
    do_plot: bool,
    do_plot_violin: bool,
    svi_lr: f64,
    svi_n_steps: usize,
    svi_n_samples: usize,
    retry_enabled: bool,
    force_model: Option<ParametricModel>,
    snr_threshold: f64,
    profile_t0: bool,
) -> Result<Vec<SVIBandFitOutput>, Box<dyn std::error::Error>> {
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
    let mut results: Vec<SVIBandFitOutput> = Vec::new();

    // Force all bands to follow same model as densest band, and use densest band as a reference for other bands
    let mut current_force_model = force_model;

    let max_band_length: f64 = band_entries[0].1.times.len() as f64;

    let mut reference_log_sigma: Option<Vec<f64>> = None;
    let mut reference_params: Option<Vec<f64>> = None;
    for (band_idx, (band_name, data, mags_obs)) in band_entries.iter().enumerate() {
        let fit_start = Instant::now();
        let band_length = data.times.len() as f64;

        // The sparser a band is, the less we want it to deviate from reference
        let restrict_fac = (band_length / max_band_length).sqrt() * band_length / 20.0;

        // Step 1: PSO model selection (cascade or forced model)
        let (pso_model, pso_params, pso_chi2) = if let Some(forced) = current_force_model {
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
            let solver = ParticleSwarm::new((lower, upper), 100);
            match Executor::new(problem, solver)
                .configure(|state| state.max_iters(300))
                .run()
            {
                Ok(res) => {
                    let chi2 = res.state().get_cost();
                    let params = res.state().get_best_param().unwrap().position.clone();
                    
                    (forced, params, chi2)
                }
                Err(_) => (forced, vec![], f64::INFINITY),
            }
        } else {
            let (pso_model, pso_params, pso_chi2) = pso_model_select(data);

            reference_params = Some(pso_params.clone());
            current_force_model = Some(pso_model);

            (pso_model, pso_params, pso_chi2)
        };

        let pso_time = fit_start.elapsed().as_secs_f64();

        // Skip band if PSO failed to find any valid params
        if pso_params.is_empty() {
            eprintln!("  [{}] PSO returned no params, skipping band", band_name);
            continue;
        }

        // Step 1b: Profile t0 grid search (reference band only)
        let (pso_params, pso_chi2) = if profile_t0 && band_idx == 0 {
            profile_t0_search(data, pso_model, &pso_params, pso_chi2, restrict_fac)
        } else {
            (pso_params, pso_chi2)
        };


        // Step 2: SVI refinement (with optional retry)
        let svi_start = Instant::now();
        let n_dof = (band_length - pso_model.n_params() as f64).max(0.0);

        let ref_ls = reference_log_sigma.as_deref().unwrap_or(&[]);
        let mut svi_result = if n_dof < 5.0 && pso_model != ParametricModel::MetzgerKN && band_idx != 0 {
            fit_amplitude_only(pso_model, &pso_params, ref_ls, data)
        } else {
            svi_fit(pso_model, data, svi_n_steps, svi_n_samples, svi_lr, Some(&pso_params), reference_log_sigma.as_deref())
        };

        if retry_enabled && (svi_result.elbo.is_nan() || svi_result.elbo < -1000.0) && svi_result.elbo != f64::NEG_INFINITY {
            // Catastrophic failure — retry with conservative settings
            let retry_lr = if svi_lr > 0.005 { 0.005 } else { svi_lr * 2.0 };
            let retry_result = svi_fit(pso_model, data, svi_n_steps, svi_n_samples.max(8), retry_lr, Some(&pso_params), reference_log_sigma.as_deref());
            if retry_result.elbo > svi_result.elbo {
                svi_result = retry_result;
            }
        }

        if band_idx == 0 {
            reference_log_sigma = Some(svi_result.log_sigma.clone());
            reference_params = Some(svi_result.mu.clone());
        }
            
        // Step 3: Profile-likelihood refinement of t0 (always-on, negligible cost)
        if n_dof > 3.0 { profile_t0_refine(&mut svi_result, data)};

        let svi_time = svi_start.elapsed().as_secs_f64();

        // Compute reduced chi² in magnitude space using SVI posterior mean
        let svi_preds = eval_model_batch(pso_model, &svi_result.mu, &data.times);
        let mut mag_chi2_sum = 0.0;
        let mut mag_chi2_n = 0usize;
        for i in 0..data.times.len() {
            if data.is_upper[i] { continue; }
            let pred_flux = svi_preds[i] * data.peak_flux_obs;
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
            let pred = posterior_predict(svi_result.model, &svi_result.mu, &svi_result.log_sigma, &times_pred, data.peak_flux_obs, 500, zp);
            let mag_errors: Vec<f64> = data
                .flux_err
                .iter()
                .zip(data.flux.iter())
                .map(|(err, flux)| if *flux > 0.0 { 1.0857 * err / flux } else { 0.1 })
                .collect();
            let legend_label = format!(
                "{} SVI-{} (ELBO={:.1}; N={})",
                band_name, svi_result.model.name(), svi_result.elbo, data.times.len()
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

        results.push(SVIBandFitOutput {
            object: object_name.to_string(),
            band: band_name.clone(),
            model: pso_model,
            pso_params: pso_params,
            pso_chi2,
            svi_mu: svi_result.mu.clone(),
            svi_log_sigma: svi_result.log_sigma.clone(),
            svi_elbo: svi_result.elbo,
            pso_time_s: pso_time,
            svi_time_s: svi_time,
            n_obs: data.times.len(),
            mag_chi2,
        });

    }

    // Write per-object CSV
    let mut csv_rows = Vec::new();
    for r in &results {
        let param_names = r.model.param_names();
        for (i, name) in param_names.iter().enumerate() {
            let sigma = r.svi_log_sigma[i].exp();
            csv_rows.push(format!(
                "{},{},{},{},{:.6},{:.6},{:.6},{:.4},{:.4},{:.4}",
                r.object, r.band, r.model.name(), name,
                r.pso_params[i], r.svi_mu[i], sigma, r.pso_chi2, r.svi_elbo, r.mag_chi2,
            ));
        }
    }
    let csv_path = output_dir.join(format!("{}_svi_params.csv", object_name));
    let mut csv_content =
        String::from("object,band,model,param,pso_value,svi_mean,svi_std,pso_chi2,svi_elbo,mag_chi2\n");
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

    // Parse --lr=0.01 (learning rate for SVI)
    let svi_lr: f64 = args.iter()
        .find_map(|a| a.strip_prefix("--lr=").and_then(|v| v.parse().ok()))
        .unwrap_or(0.005);

    // Parse --n-steps=1000 (SVI optimization steps)
    let svi_n_steps: usize = args.iter()
        .find_map(|a| a.strip_prefix("--n-steps=").and_then(|v| v.parse().ok()))
        .unwrap_or(3000);

    // Parse --n-samples=4 (MC samples per SVI step)
    let svi_n_samples: usize = args.iter()
        .find_map(|a| a.strip_prefix("--n-samples=").and_then(|v| v.parse().ok()))
        .unwrap_or(30);

    // Parse --retry (retry with different settings if ELBO is catastrophic)
    let retry_enabled = args.iter().any(|a| a == "--retry");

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
            eprintln!("Usage: fit_svi_lightcurves [--no-plot] [--quiet] [file.csv ... | dir]");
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

    let output_dir = Path::new("svi_plots");
    fs::create_dir_all(output_dir)?;

    let progress = AtomicUsize::new(0);
    let n_targets = targets.len();

    let total_start = Instant::now();
    let file_results: Vec<(String, Result<Vec<SVIBandFitOutput>, String>)> = targets
        .par_iter()
        .map(|t| {
            let result = process_file(
                t, output_dir, do_plot, do_plot_violin, svi_lr, svi_n_steps, svi_n_samples,
                retry_enabled, force_model, snr_threshold, profile_t0,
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

    let mut all_results: Vec<SVIBandFitOutput> = Vec::new();
    let mut n_success = 0usize;
    let mut n_bands_total = 0usize;
    let mut total_pso_time = 0.0f64;
    let mut total_svi_time = 0.0f64;

    for (t, result) in file_results {
        match result {
            Ok(band_results) => {
                if !band_results.is_empty() {
                    n_success += 1;
                }
                for r in &band_results {
                    total_pso_time += r.pso_time_s;
                    total_svi_time += r.svi_time_s;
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
    let global_csv_path = output_dir.join("all_svi_params.csv");
    let mut csv = String::from(
        "object,band,model,param,pso_value,svi_mean,svi_std,pso_chi2,svi_elbo,mag_chi2\n",
    );
    for r in &all_results {
        let names = r.model.param_names();
        for (i, name) in names.iter().enumerate() {
            let sigma = r.svi_log_sigma[i].exp();
            csv.push_str(&format!(
                "{},{},{},{},{:.6},{:.6},{:.6},{:.4},{:.4},{:.4}\n",
                r.object, r.band, r.model.name(), name,
                r.pso_params[i], r.svi_mu[i], sigma, r.pso_chi2, r.svi_elbo, r.mag_chi2,
            ));
        }
    }
    fs::write(&global_csv_path, csv)?;

    // Comparison plot
    if !all_results.is_empty() {
        let cmp_path = output_dir.join("pso_vs_svi_comparison.png");
        plot_comparison(&all_results, &cmp_path)?;
        println!("  Comparison plot: {}", cmp_path.display());
    }

    // Throughput analysis
    println!("\n=== Throughput Analysis ===");
    println!("  Objects processed: {}/{}", n_success, targets.len());
    println!("  Bands fitted:     {}", n_bands_total);
    println!();
    println!("  Total wall time:   {:.2}s", total_elapsed);
    println!("  PSO time (sum):    {:.2}s", total_pso_time);
    println!("  SVI time (sum):    {:.2}s", total_svi_time);
    println!("  Fit time (sum):    {:.2}s  (PSO+SVI, excludes I/O and plotting)", total_pso_time + total_svi_time);
    println!();
    if n_success > 0 {
        let fit_time = total_pso_time + total_svi_time;
        println!("  Objects/sec (wall):   {:.1}", n_success as f64 / total_elapsed);
        println!("  Objects/sec (fit):    {:.1}", n_success as f64 / fit_time);
        println!("  Bands/sec (fit):      {:.1}", n_bands_total as f64 / fit_time);
        println!("  Avg PSO/band:         {:.4}s", total_pso_time / n_bands_total as f64);
        println!("  Avg SVI/band:         {:.4}s", total_svi_time / n_bands_total as f64);
        println!("  Avg total/band:       {:.4}s", fit_time / n_bands_total as f64);
    }
    println!();
    println!("  Global CSV: {}", global_csv_path.display());

    Ok(())
}

