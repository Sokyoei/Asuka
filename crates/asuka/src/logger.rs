use std::fs;

use tracing_appender::rolling::{RollingFileAppender, Rotation};
use tracing_subscriber::{EnvFilter, fmt, prelude::*};

use crate::ASUKA_ROOT;

pub fn init_logging() {
    let log_dir = ASUKA_ROOT.join("logs");
    fs::create_dir_all(&log_dir).expect("failed to create logs directory");

    let file_appender = RollingFileAppender::builder()
        .rotation(Rotation::DAILY)
        .max_log_files(30)
        .filename_prefix("Asuka")
        .filename_suffix("log")
        .build(&log_dir)
        .expect("failed to build rolling file appender");

    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    tracing_subscriber::registry()
        .with(env_filter)
        .with(
            fmt::layer()
                .with_ansi(true)
                .with_file(true)
                .with_line_number(true)
                .with_target(false)
                .with_writer(std::io::stdout),
        )
        .with(
            fmt::layer()
                .with_ansi(false)
                .with_file(true)
                .with_line_number(true)
                .with_target(false)
                .with_writer(file_appender),
        )
        .init();
}
