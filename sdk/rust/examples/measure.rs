use serde_json::json;
use spaniel_client::{Error, Stream};
use std::{env, fs, io::Write};

fn main() -> Result<(), Error> {
    let mut paths = env::args_os().skip(1).peekable();
    if paths.peek().is_none() {
        return Err("pass one or more JPEG or PNG files in capture order".into());
    }
    let port = env::var("SPANIEL_PORT")
        .unwrap_or_else(|_| "8765".into())
        .parse()?;
    let token = env::var("SPANIEL_TOKEN").unwrap_or_default();
    let mut questions =
        [json!({"id":"crew","type":"count","text":"How many workers are visible?"})];
    let mut stream = Stream::open(port, &token, &questions)?;
    let mut out = std::io::stdout().lock();
    let measured = paths
        .enumerate()
        .try_for_each(|(i, path)| -> Result<(), Error> {
            if i == 3 {
                questions[0]["text"] = json!("How many workers are wearing orange vests?");
                writeln!(out, "{}", stream.replace(&questions)?)?;
            }
            let image = fs::read(path)?;
            writeln!(out, "{}", stream.send(&image, Some(i as u64 * 200), false)?)?;
            Ok(())
        });
    let end = stream.close();
    measured?;
    writeln!(out, "{}", end?)?;
    Ok(())
}
