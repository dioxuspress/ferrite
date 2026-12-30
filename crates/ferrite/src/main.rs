use ferrite::run_full_ferrite_v1_verification;
use ferrite_core::{FerriteResult, default_fixture_path};

#[tokio::main]
async fn main() -> FerriteResult<()> {
  let summary = run_full_ferrite_v1_verification(&default_fixture_path(), 50, 500_000).await?;
  let pretty = serde_json::to_string_pretty(&summary)?;
  println!("{pretty}");
  Ok(())
}
