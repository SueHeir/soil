//! SOIL input wrapper around [`grass_io::InputPlugin`] adding the banner and `--schedule` flag.

use std::env;

use grass_app::prelude::*;

pub use grass_io::{load_toml, Config, Input};

/// Prints the SOIL banner, handles `--schedule`, and delegates CLI/TOML loading to [`grass_io::InputPlugin`].
///
/// No-ops if a [`Config`] resource is already present.
pub struct InputPlugin;

impl Plugin for InputPlugin {
    fn build(&self, app: &mut App) {
        if app.get_resource_ref::<Config>().is_some() {
            return;
        }

        let args: Vec<String> = env::args().collect();
        let schedule = args.iter().any(|a| a == "--schedule");

        print_banner();

        app.add_plugins(grass_io::InputPlugin);

        if schedule {
            app.enable_schedule_print();
        }
    }
}

/// Print the SOIL ASCII banner (rank-0 only, detected via MPI env vars).
pub fn print_banner() {
    let is_rank0 = match env::var("OMPI_COMM_WORLD_RANK")
        .or_else(|_| env::var("PMI_RANK"))
        .or_else(|_| env::var("PMIX_RANK"))
    {
        Ok(r) => r == "0",
        Err(_) => true,
    };
    if is_rank0 {
        println!();
        println!("   o-o  o-o  o  o   ");
        println!("  |     | |  |  |   ");
        println!("   o-o  | |  |  |   ");
        println!("      | | |  |  |   ");
        println!("   o-o  o-o  o  o-o ");
        println!("  Substrate for Off-lattice Interacting Lagrangians");
        println!();
    }
}
