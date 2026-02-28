// ---------------------------------------------------------------------------
// Plotting
// ---------------------------------------------------------------------------

use std::collections::HashMap;
use std::path::Path;

use plotters::prelude::*;

use crate::svi::{PosteriorPrediction, SVIBandFitOutput};

pub struct BandPlot {
    pub times_obs: Vec<f64>,
    pub mags_obs: Vec<f64>,
    pub mag_errors: Vec<f64>,
    pub pred: PosteriorPrediction,
    pub pso_mags: Vec<f64>,
    pub label: String,
    pub legend_label: String,
}

pub fn plot_results(
    band_plots: &[BandPlot],
    output_path: &Path,
    _object_name: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if band_plots.is_empty() {
        return Ok(());
    }

    // Determine ranges
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    let mut mag_min = f64::INFINITY;
    let mut mag_max = f64::NEG_INFINITY;

    for b in band_plots {
        for &t in &b.times_obs {
            t_min = t_min.min(t);
            t_max = t_max.max(t);
        }
        for &m in b.mags_obs.iter().chain(b.pred.mags_median.iter()) {
            if m.is_finite() {
                mag_min = mag_min.min(m);
                mag_max = mag_max.max(m);
            }
        }
    }

    let mag_pad = (mag_max - mag_min) * 0.15;
    let y_top = (mag_max + mag_pad).min(25.0);
    let y_bottom = (mag_min - mag_pad).max(15.0);

    let colors: HashMap<&str, RGBColor> = [
        ("g", BLUE),
        ("r", RED),
        ("i", GREEN),
        ("ZTF_g", BLUE),
        ("ZTF_r", RED),
        ("ZTF_i", GREEN),
    ]
    .iter()
    .cloned()
    .collect();

    let root = BitMapBackend::new(output_path, (1600, 900)).into_drawing_area();
    root.fill(&WHITE)?;
    let mut chart = ChartBuilder::on(&root)
        .margin(12)
        .x_label_area_size(70)
        .y_label_area_size(90)
        .build_cartesian_2d(t_min..t_max, y_top..y_bottom)?;

    chart
        .configure_mesh()
        .x_desc("Time (days)")
        .y_desc("Magnitude")
        .x_label_style(("sans-serif", 24))
        .y_label_style(("sans-serif", 24))
        .draw()?;

    for b in band_plots {
        let color = colors.get(b.label.as_str()).unwrap_or(&BLACK);

        // Uncertainty band
        if !b.pred.mags_upper.is_empty() {
            let mut area: Vec<(f64, f64)> = Vec::new();
            for i in 0..b.pred.times.len() {
                if b.pred.mags_upper[i].is_finite() {
                    area.push((b.pred.times[i], b.pred.mags_upper[i]));
                }
            }
            for i in (0..b.pred.times.len()).rev() {
                if b.pred.mags_lower[i].is_finite() {
                    area.push((b.pred.times[i], b.pred.mags_lower[i]));
                }
            }
            chart.draw_series(std::iter::once(Polygon::new(area, color.mix(0.18).filled())))?;
        }

        // Model curve (posterior median)
        let model_pts: Vec<(f64, f64)> = b
            .pred
            .times
            .iter()
            .zip(b.pred.mags_median.iter())
            .filter(|(_, m)| m.is_finite())
            .map(|(t, m)| (*t, *m))
            .collect();
        chart
            .draw_series(LineSeries::new(model_pts, color.stroke_width(2)))?
            .label(b.legend_label.clone())
            .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], color.stroke_width(2)));

        // PSO curve (dashed)
        let pso_pts: Vec<(f64, f64)> = b.pred.times.iter()
            .zip(b.pso_mags.iter())
            .filter(|(_, m)| m.is_finite())
            .map(|(t, m)| (*t, *m))
            .collect();
        chart.draw_series(DashedLineSeries::new(pso_pts, 8, 4, color.mix(0.5).stroke_width(1)))?;

        // PSO curve (dashed)
        let pso_pts: Vec<(f64, f64)> = b.pred.times.iter()
            .zip(b.pso_mags.iter())
            .filter(|(_, m)| m.is_finite())
            .map(|(t, m)| (*t, *m))
            .collect();
        chart.draw_series(DashedLineSeries::new(pso_pts, 8, 4, color.mix(0.5).stroke_width(1)))?;

        // Error bars
        for ((t, m), err) in b.times_obs.iter().zip(b.mags_obs.iter()).zip(b.mag_errors.iter()) {
            chart.draw_series(std::iter::once(PathElement::new(
                vec![(*t, m - err), (*t, m + err)],
                color.stroke_width(1),
            )))?;
        }

        // Observations
        chart.draw_series(b.times_obs.iter().zip(b.mags_obs.iter()).map(|(t, m)| {
            Circle::new((*t, *m), 3, color.filled())
        }))?;
    }

    chart
        .configure_series_labels()
        .background_style(&WHITE.mix(0.8))
        .border_style(&BLACK)
        .label_font(("sans-serif", 26))
        .margin(20)
        .draw()?;

    root.present()?;
    Ok(())
}




/// ----------------------------------------------------------------------
/// Plot PSO vs SVI comparison scatter: one subplot per parameter name.
/// ----------------------------------------------------------------------
pub fn plot_comparison(
    all_results: &[SVIBandFitOutput],
    output_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    // Collect unique parameter names across all models
    let param_order: Vec<&str> = vec![
        "log_a", "b", "beta", "alpha", "alpha1", "alpha2", "n", "log_gamma", "t0",
        "log_tau_rise", "log_tau_fall", "log_tau_m", "log_tau_sd",
        "log_tau_diff", "log_tau_tr", "log_t_b", "logit_f", "log_sigma_extra",
        "log10_mej", "log10_vej", "log10_kappa_r",
    ];

    // Gather (pso_val, svi_mean, svi_std) per parameter name
    let mut param_data: HashMap<String, Vec<(f64, f64, f64)>> = HashMap::new();
    for r in all_results {
        let names = r.model.param_names();
        for (i, name) in names.iter().enumerate() {
            let sigma = r.svi_log_sigma[i].exp();
            let pso = r.pso_params[i];
            let svi = r.svi_mu[i];
            if pso.is_finite() && svi.is_finite() && sigma.is_finite() {
                param_data
                    .entry(name.to_string())
                    .or_default()
                    .push((pso, svi, sigma));
            }
        }
    }

    // Only plot params that appear
    let params_to_plot: Vec<&str> = param_order
        .iter()
        .filter(|p| param_data.contains_key(**p))
        .copied()
        .collect();
    let n_panels = params_to_plot.len();
    if n_panels == 0 {
        return Ok(());
    }

    let cols = 3usize;
    let rows = (n_panels + cols - 1) / cols;
    let w = (cols as u32) * 500;
    let h = (rows as u32) * 450;

    let root = BitMapBackend::new(output_path, (w, h)).into_drawing_area();
    root.fill(&WHITE)?;
    let panels = root.split_evenly((rows, cols));

    for (idx, &pname) in params_to_plot.iter().enumerate() {
        let pts = &param_data[pname];
        // Determine axis range from data
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &(pso, svi, sigma) in pts {
            lo = lo.min(pso).min(svi - sigma);
            hi = hi.max(pso).max(svi + sigma);
        }
        let pad = (hi - lo).max(0.1) * 0.1;
        lo -= pad;
        hi += pad;

        let panel = &panels[idx];
        let mut chart = ChartBuilder::on(panel)
            .margin(8)
            .x_label_area_size(35)
            .y_label_area_size(50)
            .caption(pname, ("sans-serif", 20))
            .build_cartesian_2d(lo..hi, lo..hi)?;

        chart
            .configure_mesh()
            .x_desc("PSO")
            .y_desc("SVI mean")
            .x_label_style(("sans-serif", 14))
            .y_label_style(("sans-serif", 14))
            .draw()?;

        // Identity line
        chart.draw_series(LineSeries::new(
            vec![(lo, lo), (hi, hi)],
            BLACK.stroke_width(1),
        ))?;

        // Error bars (SVI std)
        for &(pso, svi, sigma) in pts {
            chart.draw_series(std::iter::once(PathElement::new(
                vec![(pso, svi - sigma), (pso, svi + sigma)],
                RGBColor(100, 100, 100).stroke_width(1),
            )))?;
        }

        // Scatter points
        chart.draw_series(pts.iter().map(|&(pso, svi, _)| {
            Circle::new((pso, svi), 2, BLUE.filled())
        }))?;
    }

    root.present()?;
    Ok(())
}




/// ----------------------------------------------------------------------
/// Create violin plots for each band
/// /// ----------------------------------------------------------------------
pub fn plot_results_violin(
    band_plots: &[BandPlot],
    output_path: &Path,
    _object_name: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if band_plots.is_empty() {
        return Ok(());
    }

    let colors: HashMap<&str, RGBColor> = [
        ("g", BLUE),
        ("r", RED),
        ("i", GREEN),
        ("ZTF_g", BLUE),
        ("ZTF_r", RED),
        ("ZTF_i", GREEN),
    ].iter().cloned().collect();

    for b in band_plots {
        plot_band(b, output_path, &colors)?;
    }

    Ok(())
}

fn plot_band(
    b: &BandPlot,
    output_dir: &Path,
    colors: &HashMap<&str, RGBColor>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Compute per-band axis bounds
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    let mut mag_min = f64::INFINITY;
    let mut mag_max = f64::NEG_INFINITY;

    for &t in b.times_obs.iter().chain(b.pred.times.iter()) {
        if t.is_finite() {
            t_min = t_min.min(t);
            t_max = t_max.max(t);
        }
    }
    for sample_set in &b.pred.posterior_sample {
        for &m in sample_set {
            if m.is_finite() {
                mag_min = mag_min.min(m);
                mag_max = mag_max.max(m);
            }
        }
    }
    for &m in &b.mags_obs {
        if m.is_finite() {
            mag_min = mag_min.min(m);
            mag_max = mag_max.max(m);
        }
    }

    if !t_min.is_finite() || !t_max.is_finite() || !mag_min.is_finite() || !mag_max.is_finite() {
        return Ok(());
    }

    let mag_pad = (mag_max - mag_min) * 0.15;
    let y_axis_top    = (mag_max + mag_pad).min(25.0);
    let y_axis_bottom = (mag_min - mag_pad).max(10.0);

    let max_violin_width: f64 = {
        let mut sorted = b.pred.times.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let min_gap = sorted
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&gap| gap > 0.0)
            .fold(f64::INFINITY, f64::min);
        if min_gap.is_finite() { min_gap } else { (t_max - t_min) * 0.02 }
    };

    // Build a per-band output path, e.g. "path/to/output_ZTF_r.png"
    let stem = output_dir
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("plot");
    let ext = output_dir
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("png");
    let band_filename = format!("{}_{}.{}", stem, b.label, ext);
    let band_path = output_dir.with_file_name(band_filename);

    let color = colors.get(b.label.as_str()).copied().unwrap_or(BLACK);

    let root = BitMapBackend::new(&band_path, (1600, 900)).into_drawing_area();
    root.fill(&WHITE)?;

    let t_pad = (t_max - t_min) * 0.03;
    let mut chart = ChartBuilder::on(&root)
        .margin(20)
        .x_label_area_size(50)
        .y_label_area_size(60)
        .build_cartesian_2d(
            (t_min - t_pad)..(t_max + t_pad),
            y_axis_top..y_axis_bottom,
        )?;

    chart
        .configure_mesh()
        .x_desc("Time (days)")
        .y_desc("Magnitude")
        .label_style(("sans-serif", 20))
        .draw()?;

    // Draw violins
    for (i, &t) in b.pred.sample_times.iter().enumerate() {
        let samples = &b.pred.posterior_sample[i];
        if samples.len() < 2 {
            continue;
        }

        let local_min = samples.iter().cloned().fold(f64::INFINITY,     f64::min);
        let local_max = samples.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if !local_min.is_finite() || !local_max.is_finite() {
            continue;
        }

        let range = local_max - local_min;
        if range <= 0.0 {
            chart.draw_series(std::iter::once(PathElement::new(
                vec![(t - max_violin_width * 0.1, local_min),
                     (t + max_violin_width * 0.1, local_min)],
                color.mix(0.6).stroke_width(2),
            )))?;
            continue;
        }

        let n_bins: usize = 30;
        let bin_width = range / n_bins as f64;
        let mut histogram = vec![0u32; n_bins];
        for &m in samples {
            if m.is_finite() {
                let bin = ((m - local_min) / bin_width).floor() as usize;
                histogram[bin.min(n_bins - 1)] += 1;
            }
        }

        let max_count = *histogram.iter().max().unwrap_or(&1) as f64;
        if max_count == 0.0 {
            continue;
        }

        let mut polygon: Vec<(f64, f64)> = Vec::with_capacity(n_bins * 2 + 2);
        polygon.push((t, local_min));
        for bin_idx in 0..n_bins {
            let mag_center = local_min + (bin_idx as f64 + 0.5) * bin_width;
            let half_w = (histogram[bin_idx] as f64 / max_count) * max_violin_width;
            polygon.push((t + half_w, mag_center));
        }
        polygon.push((t, local_max));
        for bin_idx in (0..n_bins).rev() {
            let mag_center = local_min + (bin_idx as f64 + 0.5) * bin_width;
            let half_w = (histogram[bin_idx] as f64 / max_count) * max_violin_width;
            polygon.push((t - half_w, mag_center));
        }

        chart.draw_series(std::iter::once(Polygon::new(
            polygon,
            color.mix(0.35).filled(),
        )))?;

        let mut sorted_samples = samples.clone();
        sorted_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = sorted_samples[sorted_samples.len() / 2];
        let tick_w = max_violin_width * 0.6;
        chart.draw_series(std::iter::once(PathElement::new(
            vec![(t - tick_w, median), (t + tick_w, median)],
            color.stroke_width(2),
        )))?;
    }

    // Draw observed points
    chart.draw_series(
        b.times_obs
            .iter()
            .zip(b.mags_obs.iter())
            .filter(|(t, m)| t.is_finite() && m.is_finite())
            .map(|(&t, &m)| Circle::new((t, m), 4, color.filled())),
    )?;

    root.present()?;
    Ok(())
}