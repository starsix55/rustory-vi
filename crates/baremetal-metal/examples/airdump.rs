// TEMP scratch tool (delete after use): convert DXIL via MSC, printing metallib size.
// Usage: airdump <dxil-file>
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dxil = std::fs::read(&args[0]).expect("read dxil");
    let msc = baremetal_metal::msc::Msc::open_default();
    match msc.convert_with(&dxil, None, None, false) {
        Ok((stage, lib)) => {
            println!("ok stage={stage} metallib={}", lib.len());
            if let Some(out) = args.get(1) {
                std::fs::write(out, &lib).expect("write metallib");
            }
        }
        Err(e) => println!("err {e}"),
    }
}
