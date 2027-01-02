use serde_json::json;
use spaniel_client::{ApiError, Error, Stream};
use std::{env, fs};

#[test]
#[ignore = "requires the loopback fixture in tests/native_smoke.py"]
fn recovery() -> Result<(), Error> {
    let data = fs::read(env::var("SPANIEL_TEST_FRAME")?)?;
    let mut qs = vec![json!({"id":"red","text":"Red?", "filter":{"votes":3}})];
    let mut stream = Stream::open(
        env::var("SPANIEL_PORT")?.parse()?,
        &env::var("SPANIEL_TOKEN")?,
        &qs,
    )?;
    let send = |s: &mut Stream, i: u64| s.send(&data, Some(i * 200), false);
    let lost = |err: Error| assert!(err.downcast_ref::<ApiError>().is_none());
    lost(send(&mut stream, 0).unwrap_err());
    let first = send(&mut stream, 0)?;
    assert_eq!(first["seq"], 0);
    assert_eq!(first["changes"], json!([]));
    lost(send(&mut stream, 1).unwrap_err());
    qs.push(json!({"id":"blue", "text":"Blue?"}));
    lost(stream.replace(&qs).unwrap_err());
    let stale = send(&mut stream, 2).unwrap_err().downcast::<ApiError>()?;
    assert_eq!(stale.details["code"], "version_conflict");
    let current = stream.refresh()?;
    assert_eq!(current["version"], 2);
    assert_eq!(current["next_seq"], 2);
    assert_eq!(current["questions"][1]["id"], "blue");
    assert_eq!(send(&mut stream, 2)?["changes"][0]["id"], "red");
    let same = stream.replace(current["questions"].as_array().unwrap())?;
    assert_eq!(same["version"], 2);
    lost(send(&mut stream, 3).unwrap_err());
    assert_eq!(stream.disconnect()?["seq"], 4);
    assert_eq!(send(&mut stream, 4)?["seq"], 4);
    lost(send(&mut stream, 5).unwrap_err());
    stream.replace(&qs[..1])?;
    let last = send(&mut stream, 6)?;
    assert_eq!(last["seq"], 6);
    assert_eq!(last["version"], 3);
    stream.close()?;
    Ok(())
}
