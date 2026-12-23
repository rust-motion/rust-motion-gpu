//! Stage 1 gate harness comparing `rust-motion-gpu` with `wgpu` 22 on Metal.

#[cfg(target_os = "macos")]
mod baseline;
#[cfg(target_os = "macos")]
mod ours;
mod scenes;
mod stats;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(not(target_os = "macos"))]
    {
        return Err("the Metal gate runs on macOS only".into());
    }

    #[cfg(target_os = "macos")]
    run_macos()
}

#[cfg(target_os = "macos")]
fn run_macos() -> Result<(), Box<dyn std::error::Error>> {
    use std::process::Command;
    use std::time::Instant;

    use baseline::Baseline;
    use ours::Ours;
    use scenes::{RECT_COUNT, SEED, rects};
    use stats::{classify, median, min_max};

    let config = parse_args(std::env::args().skip(1))?;

    let cmd_out = |program: &str, args: &[&str]| -> String {
        Command::new(program)
            .args(args)
            .output()
            .ok()
            .filter(|out| out.status.success())
            .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
            .unwrap_or_else(|| "unknown".into())
    };

    let macos = format!(
        "{} ({})",
        cmd_out("sw_vers", &["-productVersion"]),
        cmd_out("sw_vers", &["-buildVersion"])
    );
    let chip = cmd_out("sysctl", &["-n", "machdep.cpu.brand_string"]);
    let mem_bytes: u64 = cmd_out("sysctl", &["-n", "hw.memsize"])
        .parse()
        .unwrap_or(0);
    let mem_gb = mem_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let commit = cmd_out("git", &["rev-parse", "--short", "HEAD"]);

    println!("- macOS: {macos}");
    println!("- Chip: {chip}");
    println!("- Memory: {mem_gb:.1} GiB");
    println!("- Commit: `{commit}`");
    println!("- Baseline: `wgpu` 22 (Metal, HighPerformance, default limits)");
    println!(
        "- Rects per frame: {RECT_COUNT}, rounds: {}, frames per round: {} (halved at 8k)",
        config.rounds, config.frames
    );
    println!();
    println!(
        "| scene | resolution | ours ms, median (min-max) | wgpu ms, median (min-max) | wgpu/ours | verdict |"
    );
    println!("|---|---|---:|---:|---:|---|");

    for &scene in &config.scenes {
        for &(label, width, height) in &config.resolutions {
            let frames = if label == "8k" {
                (config.frames / 2).max(1)
            } else {
                config.frames
            };
            let scene_rects = rects(RECT_COUNT, width, height, SEED);

            let mut ours = Ours::new(scene, width, height)?;
            let mut baseline = Baseline::new(scene, width, height)?;

            // Correctness check before timing.
            ours.render(&scene_rects)?;
            baseline.render(&scene_rects)?;
            let ours_img = ours.snapshot()?;
            let base_img = baseline.snapshot()?;
            if ours_img.len() != base_img.len() {
                return Err(format!(
                    "{} {label}: snapshot size mismatch ({} vs {})",
                    scene.as_str(),
                    ours_img.len(),
                    base_img.len()
                )
                .into());
            }
            let mean_diff = ours_img
                .iter()
                .zip(&base_img)
                .map(|(a, b)| f64::from(a.abs_diff(*b)))
                .sum::<f64>()
                / ours_img.len() as f64;
            if mean_diff > 2.0 {
                return Err(format!(
                    "{} {label}: output mismatch (mean abs diff {mean_diff:.3} > 2.0)",
                    scene.as_str()
                )
                .into());
            }

            // One warm-up round per backend.
            for _ in 0..frames {
                ours.render(&scene_rects)?;
            }
            for _ in 0..frames {
                baseline.render(&scene_rects)?;
            }

            let mut ours_ms = Vec::with_capacity(config.rounds);
            let mut theirs_ms = Vec::with_capacity(config.rounds);
            for round in 0..config.rounds {
                if round % 2 == 0 {
                    let t0 = Instant::now();
                    for _ in 0..frames {
                        ours.render(&scene_rects)?;
                    }
                    ours_ms.push(t0.elapsed().as_secs_f64() * 1000.0 / frames as f64);

                    let t1 = Instant::now();
                    for _ in 0..frames {
                        baseline.render(&scene_rects)?;
                    }
                    theirs_ms.push(t1.elapsed().as_secs_f64() * 1000.0 / frames as f64);
                } else {
                    let t1 = Instant::now();
                    for _ in 0..frames {
                        baseline.render(&scene_rects)?;
                    }
                    theirs_ms.push(t1.elapsed().as_secs_f64() * 1000.0 / frames as f64);

                    let t0 = Instant::now();
                    for _ in 0..frames {
                        ours.render(&scene_rects)?;
                    }
                    ours_ms.push(t0.elapsed().as_secs_f64() * 1000.0 / frames as f64);
                }
            }

            let ours_med = median(&ours_ms);
            let (ours_min, ours_max) = min_max(&ours_ms);
            let theirs_med = median(&theirs_ms);
            let (theirs_min, theirs_max) = min_max(&theirs_ms);
            let ratio = theirs_med / ours_med;
            let verdict = classify(&ours_ms, &theirs_ms);
            println!(
                "| {} | {label} | {ours_med:.2} ({ours_min:.2}-{ours_max:.2}) | {theirs_med:.2} ({theirs_min:.2}-{theirs_max:.2}) | {ratio:.2}x | {} |",
                scene.as_str(),
                verdict.as_str()
            );
        }
    }

    Ok(())
}

#[cfg(target_os = "macos")]
struct Config {
    resolutions: Vec<(&'static str, u32, u32)>,
    scenes: Vec<scenes::Scene>,
    rounds: usize,
    frames: usize,
}

#[cfg(target_os = "macos")]
fn parse_args(args: impl Iterator<Item = String>) -> Result<Config, Box<dyn std::error::Error>> {
    let mut resolutions = vec![
        ("1080p", 1920, 1080),
        ("4k", 3840, 2160),
        ("8k", 7680, 4320),
    ];
    let mut scenes = vec![
        scenes::Scene::Rects,
        scenes::Scene::Blur,
        scenes::Scene::PixelBuffer,
    ];
    let mut rounds = 5usize;
    let mut frames = 60usize;

    let mut iter = args;
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--resolutions" => {
                let value = iter.next().ok_or("missing value for --resolutions")?;
                resolutions = value
                    .split(',')
                    .map(|item| match item {
                        "720p" => Ok(("720p", 1280, 720)),
                        "1080p" => Ok(("1080p", 1920, 1080)),
                        "4k" => Ok(("4k", 3840, 2160)),
                        "8k" => Ok(("8k", 7680, 4320)),
                        other => Err(format!(
                            "unknown resolution `{other}`; expected 720p, 1080p, 4k, or 8k"
                        )),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--scenes" => {
                let value = iter.next().ok_or("missing value for --scenes")?;
                scenes = value
                    .split(',')
                    .map(scenes::Scene::parse)
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--rounds" => {
                let value = iter.next().ok_or("missing value for --rounds")?;
                rounds = value.parse()?;
                if rounds == 0 {
                    return Err("--rounds must be at least 1".into());
                }
            }
            "--frames" => {
                let value = iter.next().ok_or("missing value for --frames")?;
                frames = value.parse()?;
                if frames == 0 {
                    return Err("--frames must be at least 1".into());
                }
            }
            other => return Err(format!("unknown argument `{other}`").into()),
        }
    }

    Ok(Config {
        resolutions,
        scenes,
        rounds,
        frames,
    })
}
