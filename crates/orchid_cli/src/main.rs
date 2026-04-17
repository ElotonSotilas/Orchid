//! Development CLI for binary IR workflows.

mod commands;

use clap::Parser;
use commands::Cli;

fn main() {
    let cli = Cli::parse();
    println!("{}", commands::run(cli));
}

#[cfg(test)]
mod tests {
    use super::commands::{self, Cli, CliCommand};

    #[test]
    fn help_is_available() {
        let output = commands::run(Cli { command: None });
        assert!(output.contains("Usage"));
    }

    #[test]
    fn verify_bin_requires_path() {
        let cli = <Cli as clap::Parser>::try_parse_from(["orchid", "verify-bin"]);
        assert!(cli.is_err());
    }

    #[test]
    fn compile_bin_requires_path() {
        let cli = <Cli as clap::Parser>::try_parse_from(["orchid", "compile-bin"]);
        assert!(cli.is_err());
    }

    #[test]
    fn compile_bin_accepts_output_flag() {
        let cli = <Cli as clap::Parser>::try_parse_from([
            "orchid",
            "compile-bin",
            "/tmp/in.bin",
            "-o",
            "/tmp/out.raw",
            "--strict",
        ]);
        assert!(cli.is_ok());
    }

    #[test]
    fn compile_bin_accepts_arch_and_subset_flags() {
        let cli = <Cli as clap::Parser>::try_parse_from([
            "orchid",
            "compile-bin",
            "/tmp/in.bin",
            "--arch",
            "x86-64",
            "--subset",
            "haswell",
        ]);
        assert!(cli.is_ok());
    }

    #[test]
    fn compile_bin_accepts_aarch64_subset_flags() {
        let cli = <Cli as clap::Parser>::try_parse_from([
            "orchid",
            "compile-bin",
            "/tmp/in.bin",
            "--arch",
            "aarch64",
            "--subset",
            "neoverse-n1",
        ]);
        assert!(cli.is_ok());
    }

    #[test]
    fn verify_bin_accepts_strict_flag() {
        let cli = <Cli as clap::Parser>::try_parse_from([
            "orchid",
            "verify-bin",
            "/tmp/input.bin",
            "--strict",
        ]);
        assert!(cli.is_ok());
        let parsed = cli.expect("cli parse");
        assert!(matches!(
            parsed.command,
            Some(CliCommand::VerifyBin {
                strict: true,
                json: false,
                ..
            })
        ));
    }
}
