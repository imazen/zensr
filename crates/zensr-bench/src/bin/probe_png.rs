fn main() {
    let path = std::env::args().nth(1).unwrap();
    let data = std::fs::read(&path).unwrap();
    match zenpng::decode(
        &data,
        &zenpng::PngDecodeConfig::default(),
        &enough::Unstoppable,
    ) {
        Ok(o) => {
            let v = o.pixels.as_view();
            println!(
                "OK {}x{} fmt={:?} bpp={}",
                v.width(),
                v.height(),
                v.format(),
                v.format().layout().bytes_per_pixel()
            );
        }
        Err(e) => println!("ERR {e}"),
    }
}
