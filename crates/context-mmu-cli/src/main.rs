#![forbid(unsafe_code)]

use context_mmu_rpc::Session;
use std::io::{self, BufRead, Write};

fn main() -> io::Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("--version" | "-V") => {
            println!("context-mmu {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("--help" | "-h") => {
            println!(
                "context-mmu\nRead JSON-RPC 2.0 lines on stdin. Methods: init, step, pack, replay, encode.\nEach input requires an id and params. See README.md for examples."
            );
            return Ok(());
        }
        None => {}
        Some(arg) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unknown argument: {arg}"),
            ));
        }
    }
    let mut session = Session::default();
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        writeln!(out, "{}", session.call(&line?))?;
        out.flush()?;
    }
    Ok(())
}
