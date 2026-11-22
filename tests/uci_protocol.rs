use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

#[test]
fn uci_subprocess_handshake_multipv_and_async_stop() {
    let bin = env!("CARGO_BIN_EXE_xiangqix-engine");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn xiangqix-engine");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    writeln!(stdin, "uci").unwrap();
    stdin.flush().unwrap();

    let mut saw_id_name = false;
    let mut saw_uciok = false;
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 {
        let t = line.trim();
        if t.starts_with("id name XiangqiX Engine") {
            saw_id_name = true;
        }
        if t == "uciok" {
            saw_uciok = true;
            break;
        }
        line.clear();
    }
    assert!(saw_id_name, "missing id name");
    assert!(saw_uciok, "missing uciok");

    writeln!(stdin, "setoption name Hash value 16").unwrap();
    writeln!(stdin, "setoption name MultiPV value 3").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();

    line.clear();
    reader.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "readyok");

    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "go depth 4").unwrap();
    stdin.flush().unwrap();

    let mut saw_pv3 = false;
    let mut bestmove = None;
    line.clear();
    while reader.read_line(&mut line).unwrap() > 0 {
        let t = line.trim().to_string();
        if t.contains("multipv 3") {
            saw_pv3 = true;
        }
        if t.starts_with("bestmove ") {
            bestmove = Some(t);
            break;
        }
        line.clear();
    }
    assert!(saw_pv3, "expected multipv 3 info line");
    assert!(bestmove.is_some(), "expected bestmove");

    // Test go infinite + async stop
    writeln!(stdin, "go infinite").unwrap();
    stdin.flush().unwrap();
    thread::sleep(Duration::from_millis(80));
    writeln!(stdin, "stop").unwrap();
    stdin.flush().unwrap();

    let mut stopped_best = false;
    line.clear();
    while reader.read_line(&mut line).unwrap() > 0 {
        if line.trim().starts_with("bestmove ") {
            stopped_best = true;
            break;
        }
        line.clear();
    }
    assert!(stopped_best, "expected bestmove after stop");

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().unwrap();
    assert!(status.success());
}
