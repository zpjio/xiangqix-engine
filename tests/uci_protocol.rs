use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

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

    // Test go infinite + async stop with Threads = 4 (Lazy SMP)
    writeln!(stdin, "setoption name Threads value 4").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "readyok");

    writeln!(stdin, "setoption name MultiPV value 1").unwrap();
    writeln!(stdin, "go infinite").unwrap();
    stdin.flush().unwrap();
    thread::sleep(Duration::from_millis(80));
    writeln!(stdin, "stop").unwrap();
    stdin.flush().unwrap();

    let mut smp_best = false;
    line.clear();
    while reader.read_line(&mut line).unwrap() > 0 {
        if line.trim().starts_with("bestmove ") {
            smp_best = true;
            break;
        }
        line.clear();
    }
    assert!(smp_best, "expected bestmove after Threads=4 async stop");

    // Test go ponder + ponderhit + searchmoves + eval + stop-then-isready ordering
    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "eval").unwrap();
    stdin.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert!(
        line.trim().starts_with("info string eval "),
        "expected eval info line, got: {line}"
    );

    writeln!(stdin, "go ponder movetime 30 searchmoves h2e2 b0c2").unwrap();
    stdin.flush().unwrap();
    thread::sleep(Duration::from_millis(50));
    writeln!(stdin, "ponderhit").unwrap();
    stdin.flush().unwrap();

    let mut ponder_best: Option<String> = None;
    line.clear();
    while reader.read_line(&mut line).unwrap() > 0 {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("bestmove ") {
            ponder_best = rest.split_whitespace().next().map(str::to_string);
            break;
        }
        line.clear();
    }
    let bm_str = ponder_best.expect("expected bestmove after ponderhit");
    assert!(
        bm_str == "h2e2" || bm_str == "b0c2",
        "expected searchmoves-restricted bestmove, got {bm_str}"
    );

    // Verify stop -> isready always emits bestmove BEFORE readyok
    writeln!(stdin, "go infinite").unwrap();
    stdin.flush().unwrap();
    thread::sleep(Duration::from_millis(30));
    writeln!(stdin, "stop").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();

    let mut saw_bestmove_before_ready = false;
    line.clear();
    while reader.read_line(&mut line).unwrap() > 0 {
        let t = line.trim();
        if t.starts_with("bestmove ") {
            saw_bestmove_before_ready = true;
        } else if t == "readyok" {
            assert!(
                saw_bestmove_before_ready,
                "readyok arrived before bestmove after stop!"
            );
            break;
        }
        line.clear();
    }

    // Test OwnBook option returning instant opening book move from startpos
    writeln!(stdin, "setoption name BookVariety value 0").unwrap();
    writeln!(stdin, "setoption name OwnBook value true").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "readyok");

    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "go movetime 50").unwrap();
    stdin.flush().unwrap();

    let mut book_bm = None;
    line.clear();
    while reader.read_line(&mut line).unwrap() > 0 {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("bestmove ") {
            book_bm = rest.split_whitespace().next().map(str::to_string);
            break;
        }
        line.clear();
    }
    assert_eq!(book_bm.as_deref(), Some("h2e2"));
    writeln!(stdin, "setoption name OwnBook value false").unwrap();

    // Test UCI_ShowWDL + `go mate 2` solver mode
    writeln!(stdin, "setoption name UCI_ShowWDL value true").unwrap();
    writeln!(
        stdin,
        "position fen 3ak4/4p2r1/9/9/9/9/9/9/7R1/3K4R w - - 0 1"
    )
    .unwrap();
    writeln!(stdin, "go mate 2").unwrap();
    stdin.flush().unwrap();

    let mut saw_wdl = false;
    let mut mate_bm = None;
    line.clear();
    while reader.read_line(&mut line).unwrap() > 0 {
        let t = line.trim();
        if t.contains(" wdl 1000 0 0 ") {
            saw_wdl = true;
        }
        if let Some(rest) = t.strip_prefix("bestmove ") {
            mate_bm = rest.split_whitespace().next().map(str::to_string);
            break;
        }
        line.clear();
    }
    assert!(saw_wdl, "expected wdl 1000 0 0 in UCI_ShowWDL info output");
    assert_eq!(mate_bm.as_deref(), Some("i0i9"));

    // Test UCCI protocol compatibility (`ucci` -> `ucciok`, `setoption usebook false`, `go time 40`)
    writeln!(stdin, "ucci").unwrap();
    stdin.flush().unwrap();
    let mut saw_ucciok = false;
    line.clear();
    while reader.read_line(&mut line).unwrap() > 0 {
        if line.trim() == "ucciok" {
            saw_ucciok = true;
            break;
        }
        line.clear();
    }
    assert!(saw_ucciok, "expected ucciok response to ucci handshake");

    writeln!(stdin, "uccinewgame").unwrap();
    writeln!(stdin, "setoption usebook false").unwrap();
    writeln!(
        stdin,
        "position fen rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR r --- 0 1"
    )
    .unwrap();
    writeln!(stdin, "go time 40 increment 10").unwrap();
    stdin.flush().unwrap();

    let mut ucci_bm = false;
    line.clear();
    while reader.read_line(&mut line).unwrap() > 0 {
        if line.trim().starts_with("bestmove ") {
            ucci_bm = true;
            break;
        }
        line.clear();
    }
    assert!(ucci_bm, "expected bestmove from UCCI go time command");

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().unwrap();
    assert!(status.success());
}

#[test]
fn uci_evalfile_v1_updates_eval_and_searches_cleanly() {
    struct TempCleanup(std::path::PathBuf);
    impl Drop for TempCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let tmp_path =
        std::env::temp_dir().join(format!("xiangqix_v1_uci_test_{}.xqnn", std::process::id()));
    let _guard = TempCleanup(tmp_path.clone());
    let weights = xiangqix_engine::NnueWeights::new_deterministic_test();
    weights.save_to_file(&tmp_path).expect("save temp .xqnn v1");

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
    let mut line = String::new();

    writeln!(stdin, "uci").unwrap();
    stdin.flush().unwrap();
    while reader.read_line(&mut line).unwrap() > 0 {
        if line.trim() == "uciok" {
            break;
        }
        line.clear();
    }

    writeln!(
        stdin,
        "setoption name EvalFile value {}",
        tmp_path.display()
    )
    .unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "readyok");

    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "eval").unwrap();
    stdin.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert!(
        line.contains("mode=nnue "),
        "expected mode=nnue after EvalFile load, got: {line}"
    );

    writeln!(stdin, "go depth 3").unwrap();
    stdin.flush().unwrap();
    let mut got_bestmove = false;
    line.clear();
    while reader.read_line(&mut line).unwrap() > 0 {
        if line.trim().starts_with("bestmove ") {
            got_bestmove = true;
            break;
        }
        line.clear();
    }
    assert!(got_bestmove, "expected bestmove using loaded .xqnn v1");

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().unwrap();
    assert!(status.success());
}

#[test]
fn uci_evalfile_hot_swap_across_256_384_512_and_ponderhit_clock() {
    struct TempCleanup(std::path::PathBuf);
    impl Drop for TempCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let pid = std::process::id();
    let p256 = std::env::temp_dir().join(format!("xiangqix_swap_256_{pid}.xqnn"));
    let p384 = std::env::temp_dir().join(format!("xiangqix_swap_384_{pid}.xqnn"));
    let p512 = std::env::temp_dir().join(format!("xiangqix_swap_512_{pid}.xqnn"));
    let _g256 = TempCleanup(p256.clone());
    let _g384 = TempCleanup(p384.clone());
    let _g512 = TempCleanup(p512.clone());

    xiangqix_engine::NnueWeights::new_deterministic_test_with_l1(256)
        .save_to_file(&p256)
        .expect("save L1=256 net");
    xiangqix_engine::NnueWeights::new_deterministic_test_with_l1(384)
        .save_to_file(&p384)
        .expect("save L1=384 net");
    xiangqix_engine::NnueWeights::new_deterministic_test_with_l1(512)
        .save_to_file(&p512)
        .expect("save L1=512 net");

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
    let mut line = String::new();

    writeln!(stdin, "uci").unwrap();
    stdin.flush().unwrap();
    while reader.read_line(&mut line).unwrap() > 0 {
        if line.trim() == "uciok" {
            break;
        }
        line.clear();
    }

    writeln!(stdin, "setoption name Threads value 2").unwrap();
    for (label, path) in [
        ("256", &p256),
        ("384", &p384),
        ("512", &p512),
        ("256", &p256),
    ] {
        writeln!(stdin, "setoption name EvalFile value {}", path.display()).unwrap();
        writeln!(stdin, "isready").unwrap();
        stdin.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), "readyok", "isready failed after {label}");

        writeln!(stdin, "position startpos").unwrap();
        writeln!(stdin, "eval").unwrap();
        stdin.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(
            line.contains("mode=nnue "),
            "expected mode=nnue after swapping to L1={label}, got: {line}"
        );

        writeln!(stdin, "go depth 3").unwrap();
        stdin.flush().unwrap();
        let mut best_mv: Option<String> = None;
        line.clear();
        while reader.read_line(&mut line).unwrap() > 0 {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("bestmove ") {
                best_mv = rest.split_whitespace().next().map(str::to_string);
                break;
            }
            line.clear();
        }
        let bm = best_mv.expect("expected bestmove after swap");
        assert_eq!(bm.len(), 4, "invalid bestmove {bm} after L1={label}");
    }

    // Verify ponderhit starts post-ponder clock cleanly instead of instant-aborting
    writeln!(stdin, "setoption name Threads value 1").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "readyok");

    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "go ponder movetime 50").unwrap();
    stdin.flush().unwrap();
    thread::sleep(Duration::from_millis(75));

    let t0 = Instant::now();
    writeln!(stdin, "ponderhit").unwrap();
    stdin.flush().unwrap();

    let mut ponder_bm: Option<String> = None;
    line.clear();
    while reader.read_line(&mut line).unwrap() > 0 {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("bestmove ") {
            ponder_bm = rest.split_whitespace().next().map(str::to_string);
            break;
        }
        line.clear();
    }
    let elapsed = t0.elapsed();
    assert!(
        ponder_bm.as_deref().is_some_and(|m| m.len() == 4),
        "expected valid bestmove after ponderhit"
    );
    assert!(
        elapsed >= Duration::from_millis(30) && elapsed < Duration::from_secs(2),
        "unexpected ponderhit elapsed time: {:?}",
        elapsed
    );

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().unwrap();
    assert!(status.success());
}

fn assert_uci_evalfile_hot_swap_sequence(specs: &[(&str, std::path::PathBuf)]) {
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
    let mut line = String::new();

    writeln!(stdin, "uci").unwrap();
    stdin.flush().unwrap();
    while reader.read_line(&mut line).unwrap() > 0 {
        if line.trim() == "uciok" {
            break;
        }
        line.clear();
    }

    writeln!(stdin, "setoption name Threads value 2").unwrap();
    for (label, path) in specs {
        writeln!(stdin, "setoption name EvalFile value {}", path.display()).unwrap();
        writeln!(stdin, "isready").unwrap();
        stdin.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), "readyok", "isready failed after {label}");

        writeln!(stdin, "position startpos").unwrap();
        writeln!(stdin, "eval").unwrap();
        stdin.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(
            line.contains("mode=nnue "),
            "expected mode=nnue after loading {label}, got: {line}"
        );

        writeln!(stdin, "go depth 5").unwrap();
        stdin.flush().unwrap();
        let mut best_mv: Option<String> = None;
        line.clear();
        while reader.read_line(&mut line).unwrap() > 0 {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("bestmove ") {
                best_mv = rest.split_whitespace().next().map(str::to_string);
                break;
            }
            line.clear();
        }
        let bm = best_mv.expect("expected bestmove after EvalFile hot-swap");
        assert_eq!(bm.len(), 4, "invalid bestmove {bm} for {label}");
    }

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().unwrap();
    assert!(status.success());
}

#[test]
fn uci_evalfile_v2_hot_swap_and_search() {
    struct TempCleanup(std::path::PathBuf);
    impl Drop for TempCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let pid = std::process::id();
    let p384 = std::env::temp_dir().join(format!("xiangqix_v2_384_{pid}.xqnn"));
    let p512 = std::env::temp_dir().join(format!("xiangqix_v2_512_{pid}.xqnn"));
    let _g384 = TempCleanup(p384.clone());
    let _g512 = TempCleanup(p512.clone());

    xiangqix_engine::NnueWeights::new_deterministic_test_v2(384)
        .save_to_file(&p384)
        .expect("save .xqnn v2 L1=384 net");
    xiangqix_engine::NnueWeights::new_deterministic_test_v2(512)
        .save_to_file(&p512)
        .expect("save .xqnn v2 L1=512 net");

    assert_uci_evalfile_hot_swap_sequence(&[
        ("v2_384", p384.clone()),
        ("v2_512", p512),
        ("v2_384_again", p384),
    ]);
}

#[test]
fn uci_evalfile_v3_hot_swap() {
    struct TempCleanup(std::path::PathBuf);
    impl Drop for TempCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let pid = std::process::id();
    let p16 = std::env::temp_dir().join(format!("xiangqix_v3_384_16_{pid}.xqnn"));
    let p32 = std::env::temp_dir().join(format!("xiangqix_v3_384_32_{pid}.xqnn"));
    let _g16 = TempCleanup(p16.clone());
    let _g32 = TempCleanup(p32.clone());

    xiangqix_engine::NnueWeights::new_deterministic_test_v3(384, 16)
        .save_to_file(&p16)
        .expect("save .xqnn v3 384x16 net");
    xiangqix_engine::NnueWeights::new_deterministic_test_v3(384, 32)
        .save_to_file(&p32)
        .expect("save .xqnn v3 384x32 net");

    assert_uci_evalfile_hot_swap_sequence(&[
        ("v3_384_16", p16.clone()),
        ("v3_384_32", p32),
        ("v3_384_16_again", p16),
    ]);
}

#[test]
fn uci_limit_strength_and_explain_commands() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_xiangqix-engine"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn xiangqix-engine");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();

    writeln!(stdin, "uci").unwrap();
    stdin.flush().unwrap();
    let mut saw_limit_opt = false;
    let mut saw_elo_opt = false;
    loop {
        line.clear();
        assert!(reader.read_line(&mut line).unwrap() > 0);
        let t = line.trim();
        if t.contains("option name UCI_LimitStrength") {
            saw_limit_opt = true;
        }
        if t.contains("option name UCI_Elo") {
            saw_elo_opt = true;
        }
        if t == "uciok" {
            break;
        }
    }
    assert!(saw_limit_opt && saw_elo_opt);

    writeln!(stdin, "setoption name Use NNUE value false").unwrap();
    writeln!(stdin, "setoption name UCI_LimitStrength value true").unwrap();
    writeln!(stdin, "setoption name UCI_Elo value 1300").unwrap();
    writeln!(stdin, "position startpos").unwrap();
    writeln!(stdin, "go movetime 80").unwrap();
    stdin.flush().unwrap();
    let mut got_bm = false;
    while reader.read_line(&mut line).unwrap() > 0 {
        if line.trim().starts_with("bestmove ") {
            got_bm = true;
            break;
        }
        line.clear();
    }
    assert!(got_bm);

    // Explain position & review move over UCI
    writeln!(stdin, "setoption name UCI_LimitStrength value false").unwrap();
    writeln!(stdin, "position fen 4k4/9/9/9/4r4/9/4R4/9/9/3K5 w - - 0 1").unwrap();
    writeln!(stdin, "explain").unwrap();
    writeln!(stdin, "explain move e3a3 depth 3").unwrap();
    writeln!(stdin, "isready").unwrap();
    stdin.flush().unwrap();

    let mut saw_explain = false;
    let mut saw_review = false;
    loop {
        line.clear();
        assert!(reader.read_line(&mut line).unwrap() > 0);
        let t = line.trim();
        if t.starts_with("info string explain_json ") && t.contains("\"motifs\":[") {
            saw_explain = true;
        }
        if t.starts_with("info string review_json ") && t.contains("\"bestUci\":\"e3e5\"") {
            saw_review = true;
        }
        if t == "readyok" {
            break;
        }
    }
    assert!(saw_explain, "expected explain_json output");
    assert!(saw_review, "expected review_json output");

    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    assert!(child.wait().unwrap().success());
}
