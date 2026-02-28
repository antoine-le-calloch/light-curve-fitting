// Physical constants (CGS)
const SECS_PER_DAY: f64 = 86400.0;
const MSUN_CGS: f64 = 1.989e33; // grams
const C_CGS: f64 = 2.998e10;    // cm/s

// ---------------------------------------------------------------------------
// Metzger 1-zone kilonova model (simplified from 300 mass layers)
// ---------------------------------------------------------------------------

/// 1-zone Metzger kilonova: Euler-step thermal energy evolution on a
/// log-spaced grid, return normalized bolometric luminosity.
/// params: [log10_mej, log10_vej, log10_kappa_r, t0, log_sigma_extra]
pub fn eval_batch(params: &[f64], obs_times: &[f64]) -> Vec<f64> {
    let m_ej = 10f64.powf(params[0]) * MSUN_CGS;
    let v_ej = 10f64.powf(params[1]) * C_CGS;
    let kappa_r = 10f64.powf(params[2]);
    let t0 = params[3];

    let phases: Vec<f64> = obs_times.iter().map(|&t| t - t0).collect();
    let phase_max = phases.iter().cloned().fold(0.01f64, f64::max);
    if phase_max <= 0.01 {
        return vec![0.0; obs_times.len()];
    }

    // Fine log-spaced integration grid (days)
    let n_grid: usize = 200;
    let log_t_min = 0.01f64.ln();
    let log_t_max = (phase_max * 1.05).ln();
    let grid_t_day: Vec<f64> = (0..n_grid)
        .map(|i| (log_t_min + (log_t_max - log_t_min) * i as f64 / (n_grid - 1) as f64).exp())
        .collect();

    // Neutron / composition parameters (effective 1-zone averages)
    let ye: f64 = 0.1;
    let xn0: f64 = 1.0 - 2.0 * ye; // 0.8

    // Initial conditions (scale by 1e40 to prevent overflow, same as original)
    let scale: f64 = 1e40;
    let e0 = 0.5 * m_ej * v_ej * v_ej;
    let mut e_th = e0 / scale;
    let mut e_kin = e0 / scale;
    let mut v = v_ej;
    let mut r = grid_t_day[0] * SECS_PER_DAY * v;

    let mut grid_lrad: Vec<f64> = Vec::with_capacity(n_grid);

    for i in 0..n_grid {
        let t_day = grid_t_day[i];
        let t_sec = t_day * SECS_PER_DAY;

        // Thermalization efficiency (Barnes+16 eq. 34)
        let eth_factor = 0.34 * t_day.powf(0.74);
        let eth = 0.36
            * ((-0.56 * t_day).exp()
                + if eth_factor > 1e-10 {
                    (1.0 + eth_factor).ln() / eth_factor
                } else {
                    1.0
                });

        // Heating rates (erg/g/s)
        let xn = xn0 * (-t_sec / 900.0).exp();
        let eps_neutron = 3.2e14 * xn;
        // Korobkin+Rosswog r-process
        let time_term =
            (0.5 - ((t_sec - 1.3) / 0.11).atan() / std::f64::consts::PI).max(1e-30);
        let eps_rp = 2e18 * eth * time_term.powf(1.3);
        let l_heat = m_ej * (eps_neutron + eps_rp) / scale;

        // Effective opacity (neutron-decay iron-group + r-process)
        let xr = 1.0 - xn0;
        let xn_decayed = xn0 - xn;
        let kappa_eff = 0.4 * xn_decayed + kappa_r * xr;

        // Diffusion timescale + light-crossing
        let t_diff =
            3.0 * kappa_eff * m_ej / (4.0 * std::f64::consts::PI * C_CGS * v * t_sec) + r / C_CGS;

        // Radiative luminosity
        let l_rad = if e_th > 0.0 && t_diff > 0.0 {
            e_th / t_diff
        } else {
            0.0
        };
        grid_lrad.push(l_rad);

        // PdV work
        let l_pdv = if r > 0.0 { e_th * v / r } else { 0.0 };

        // Euler step
        if i < n_grid - 1 {
            let dt_sec = (grid_t_day[i + 1] - grid_t_day[i]) * SECS_PER_DAY;
            e_th += (l_heat - l_pdv - l_rad) * dt_sec;
            if e_th < 0.0 {
                e_th = e_th.abs();
            }
            e_kin += l_pdv * dt_sec;
            v = (2.0 * e_kin * scale / m_ej).sqrt().min(C_CGS);
            r += v * dt_sec;
        }
    }

    // Normalize by peak
    let l_peak = grid_lrad.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if l_peak <= 0.0 || !l_peak.is_finite() {
        return vec![0.0; obs_times.len()];
    }
    let grid_norm: Vec<f64> = grid_lrad.iter().map(|l| l / l_peak).collect();

    // Interpolate to observation times
    phases
        .iter()
        .map(|&phase| {
            if phase <= 0.0 {
                return 0.0;
            }
            if phase <= grid_t_day[0] {
                return grid_norm[0];
            }
            if phase >= grid_t_day[n_grid - 1] {
                return *grid_norm.last().unwrap();
            }
            let idx = grid_t_day.partition_point(|&gt| gt < phase).min(n_grid - 1).max(1);
            let frac = (phase - grid_t_day[idx - 1]) / (grid_t_day[idx] - grid_t_day[idx - 1]);
            grid_norm[idx - 1] + frac * (grid_norm[idx] - grid_norm[idx - 1])
        })
        .collect()
}

pub fn eval_batch_into(params: &[f64], obs_times: &[f64], out: &mut Vec<f64>) {
    out.clear();

    let m_ej = 10f64.powf(params[0]) * MSUN_CGS;
    let v_ej = 10f64.powf(params[1]) * C_CGS;
    let kappa_r = 10f64.powf(params[2]);
    let t0 = params[3];

    let phases: Vec<f64> = obs_times.iter().map(|&t| t - t0).collect();
    let phase_max = phases.iter().cloned().fold(0.01f64, f64::max);
    if phase_max <= 0.01 {
        out.resize(obs_times.len(), 0.0);
        return;
    }

    // Fine log-spaced integration grid (days)
    let n_grid: usize = 200;
    let log_t_min = 0.01f64.ln();
    let log_t_max = (phase_max * 1.05).ln();
    let grid_t_day: Vec<f64> = (0..n_grid)
        .map(|i| (log_t_min + (log_t_max - log_t_min) * i as f64 / (n_grid - 1) as f64).exp())
        .collect();

    // Neutron / composition parameters (effective 1-zone averages)
    let ye: f64 = 0.1;
    let xn0: f64 = 1.0 - 2.0 * ye; // 0.8

    // Initial conditions (scale by 1e40 to prevent overflow, same as original)
    let scale: f64 = 1e40;
    let e0 = 0.5 * m_ej * v_ej * v_ej;
    let mut e_th = e0 / scale;
    let mut e_kin = e0 / scale;
    let mut v = v_ej;
    let mut r = grid_t_day[0] * SECS_PER_DAY * v;

    let mut grid_lrad: Vec<f64> = Vec::with_capacity(n_grid);

    for i in 0..n_grid {
        let t_day = grid_t_day[i];
        let t_sec = t_day * SECS_PER_DAY;

        // Thermalization efficiency (Barnes+16 eq. 34)
        let eth_factor = 0.34 * t_day.powf(0.74);
        let eth = 0.36
            * ((-0.56 * t_day).exp()
                + if eth_factor > 1e-10 {
                    (1.0 + eth_factor).ln() / eth_factor
                } else {
                    1.0
                });

        // Heating rates (erg/g/s)
        let xn = xn0 * (-t_sec / 900.0).exp();
        let eps_neutron = 3.2e14 * xn;
        // Korobkin+Rosswog r-process
        let time_term =
            (0.5 - ((t_sec - 1.3) / 0.11).atan() / std::f64::consts::PI).max(1e-30);
        let eps_rp = 2e18 * eth * time_term.powf(1.3);
        let l_heat = m_ej * (eps_neutron + eps_rp) / scale;

        // Effective opacity (neutron-decay iron-group + r-process)
        let xr = 1.0 - xn0;
        let xn_decayed = xn0 - xn;
        let kappa_eff = 0.4 * xn_decayed + kappa_r * xr;

        // Diffusion timescale + light-crossing
        let t_diff =
            3.0 * kappa_eff * m_ej / (4.0 * std::f64::consts::PI * C_CGS * v * t_sec) + r / C_CGS;

        // Radiative luminosity
        let l_rad = if e_th > 0.0 && t_diff > 0.0 {
            e_th / t_diff
        } else {
            0.0
        };
        grid_lrad.push(l_rad);

        // PdV work
        let l_pdv = if r > 0.0 { e_th * v / r } else { 0.0 };

        // Euler step
        if i < n_grid - 1 {
            let dt_sec = (grid_t_day[i + 1] - grid_t_day[i]) * SECS_PER_DAY;
            e_th += (l_heat - l_pdv - l_rad) * dt_sec;
            if e_th < 0.0 {
                e_th = e_th.abs();
            }
            e_kin += l_pdv * dt_sec;
            v = (2.0 * e_kin * scale / m_ej).sqrt().min(C_CGS);
            r += v * dt_sec;
        }
    }

    // Normalize by peak
    let l_peak = grid_lrad.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if l_peak <= 0.0 || !l_peak.is_finite() {
        out.resize(obs_times.len(), 0.0);
        return;
    }
    let grid_norm: Vec<f64> = grid_lrad.iter().map(|l| l / l_peak).collect();

    out.extend(phases.iter().map(|&phase| {
        if phase <= 0.0 { return 0.0; }
        if phase <= grid_t_day[0] { return grid_norm[0]; }
        if phase >= grid_t_day[n_grid - 1] { return *grid_norm.last().unwrap(); }
        let idx = grid_t_day.partition_point(|&gt| gt < phase).min(n_grid - 1).max(1);
        let frac = (phase - grid_t_day[idx - 1]) / (grid_t_day[idx] - grid_t_day[idx - 1]);
        grid_norm[idx - 1] + frac * (grid_norm[idx] - grid_norm[idx - 1])
    }));
}


/// Gradient for MetzgerKN, written into a flat buffer (n_times * n_params, row-major).
pub fn grad_batch_into(params: &[f64], times: &[f64], out: &mut [f64]) {
    let n_times = times.len();
    let n_params = 5;
    let n_phys = 4;

    let base = eval_batch(params, times);
    let eps = 1e-5;
    // Zero the output
    for v in out.iter_mut() { *v = 0.0; }

    for j in 0..n_phys {
        let mut p_plus = params.to_vec();
        p_plus[j] += eps;
        let f_plus = eval_batch(&p_plus, times);
        for i in 0..n_times {
            out[i * n_params + j] = (f_plus[i] - base[i]) / eps;
        }
    }
    // out[i * n_params + 4] (log_sigma_extra) stays 0.0
}