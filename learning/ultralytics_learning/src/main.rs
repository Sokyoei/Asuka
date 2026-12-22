use asuka::{ASUKA_ROOT, init_logging};
use log::info;
use ultralytics_inference::YOLOModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_logging();

    let model_path = ASUKA_ROOT.join("models").join("yolo26n.onnx");
    let image_path = ASUKA_ROOT.join("images").join("bus.jpg");

    let mut model = YOLOModel::load(model_path)?;
    let results = model.predict(image_path)?;

    for result in &results {
        if let Some(ref boxes) = result.boxes {
            info!("Found {} detections", boxes.len());
            for i in 0..boxes.len() {
                let cls = boxes.cls()[i] as usize;
                let conf = boxes.conf()[i];
                let name = result
                    .names
                    .get(&cls)
                    .map(|s| s.as_str())
                    .unwrap_or("unknown");
                info!("  {} {:.2}", name, conf);
            }
        }
    }

    Ok(())
}
