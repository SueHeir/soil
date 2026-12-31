#![cfg(all(feature = "mpi_backend", feature = "precision-double"))]

use soil_core as core_api;
use soil_core::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend};
use std::process::Command;

#[path = "support/border.rs"]
mod border;

#[test]
fn rank_border() {
    const CHILD: &str = "SOIL_RANK_BORDER_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let grid = || {
            let mut comm = MpiCommBackend::new(get_mpi_world());
            let size = comm.size();
            comm.set_processor_grid([size, 1, 1], [comm.rank(), 0, 0]);
            comm
        };
        let comm = grid();
        println!("rank-test size={}", comm.size());
        for (origin, length) in [(0.1, 1.1), (0.0, 1.0), (-0.5, 1.0)] {
            border::check_border(grid(), origin, length, soil_core::BoundaryType::Periodic);
            border::check_migrants(grid(), origin, length);
        }
        border::check_wrap(comm);
        finalize_mpi();
        return;
    }

    for size in [2, 4] {
        let output = Command::new("mpirun")
            .args([
                "--timeout",
                "60",
                "--oversubscribe",
                "-np",
                &size.to_string(),
            ])
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", "rank_border", "--nocapture", "--quiet"])
            .env(CHILD, "1")
            .output()
            .expect("mpirun is required");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        println!("{stdout}");
        assert!(output.status.success(), "mpirun -np {size}: {stderr}");
        let reports: Vec<_> = stdout
            .lines()
            .filter(|line| line.starts_with("rank-test size="))
            .collect();
        assert_eq!(reports, vec![format!("rank-test size={size}"); size]);
    }
}
