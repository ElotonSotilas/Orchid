//! Pluggable linker facade.
//!
//! Host drivers pick a default implementation on known operating systems (typically the
//! platform C compiler driver on Unix and `lld-link` on Windows). For unrecognized hosts,
//! callers supply their own [`Linker`].

use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::process::Command;

/// Inputs needed to produce a final linked artifact from object files.
#[derive(Debug, Clone)]
pub struct LinkJob {
    pub objects: Vec<PathBuf>,
    pub output: PathBuf,
    /// When true, request an executable; when false, a relocatable output is allowed.
    pub executable: bool,
    pub extra_args: Vec<OsString>,
}

#[derive(Debug)]
pub struct LinkError(String);

impl fmt::Display for LinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LinkError {}

impl LinkError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

/// Small surface the pipeline needs: run a link step and surface failures.
pub trait Linker {
    fn link(&self, job: &LinkJob) -> Result<(), LinkError>;
}

/// Uses a host-specific default ([`default_host_link`]).
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultHostLinker;

impl Linker for DefaultHostLinker {
    fn link(&self, job: &LinkJob) -> Result<(), LinkError> {
        default_host_link(job)
    }
}

/// Same as invoking [`DefaultHostLinker`].
pub fn default_host_link(job: &LinkJob) -> Result<(), LinkError> {
    match std::env::consts::OS {
        "linux" | "android" | "freebsd" | "openbsd" | "netbsd" | "macos" | "ios" | "dragonfly" => {
            unix_cc_link(job)
        }
        "windows" => windows_lld_link(job),
        other => Err(LinkError::new(format!(
            "no built-in default linker for OS `{other}`; pass a custom `Linker` implementation"
        ))),
    }
}

fn unix_cc_link(job: &LinkJob) -> Result<(), LinkError> {
    let LinkJob {
        objects,
        output,
        executable: _,
        extra_args,
    } = job;
    let mut cmd = Command::new("cc");
    cmd.arg("-o").arg(output);
    for o in objects {
        cmd.arg(o);
    }
    for a in extra_args {
        cmd.arg(a);
    }
    run_command(&mut cmd)
}

fn windows_lld_link(job: &LinkJob) -> Result<(), LinkError> {
    let LinkJob {
        objects,
        output,
        executable,
        extra_args,
    } = job;
    let mut cmd = Command::new("lld-link");
    cmd.arg(format!("/OUT:{}", output.display()));
    for o in objects {
        cmd.arg(o);
    }
    for a in extra_args {
        cmd.arg(a);
    }
    if *executable {
        cmd.arg("/SUBSYSTEM:CONSOLE");
    }
    run_command(&mut cmd)
}

#[cfg(test)]
mod tests {
    use super::{DefaultHostLinker, LinkJob};
    use std::path::PathBuf;

    #[test]
    fn default_linker_is_constructible() {
        let _ = DefaultHostLinker;
        let _job = LinkJob {
            objects: vec![PathBuf::from("a.o")],
            output: PathBuf::from("a.out"),
            executable: true,
            extra_args: Vec::new(),
        };
    }
}

fn run_command(cmd: &mut Command) -> Result<(), LinkError> {
    let status = cmd
        .status()
        .map_err(|e| LinkError::new(format!("failed to spawn `{}`: {e}", cmd.get_program().to_string_lossy())))?;
    if status.success() {
        Ok(())
    } else {
        Err(LinkError::new(format!(
            "`{}` exited with {status}",
            cmd.get_program().to_string_lossy()
        )))
    }
}
