// Use the user's uv when available. Otherwise keep a verified standalone
// executable in the user cache, separate from installed skills and artworks.
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const version = "0.8.22";
const releases = {
  "darwin-arm64": ["aarch64-apple-darwin", "3f61099e261e449527141dbf125629fab33ad696468c8c90cebbac40185a306c"],
  "darwin-x64": ["x86_64-apple-darwin", "76638fdcfa91357858771551a1c88de1f7c3b270b33ab1866f8a0618d9e442d8"],
  "linux-arm64": ["aarch64-unknown-linux-gnu", "726b72a137fda33565143325f7d31c42cd30ff9ccdf067e00d124d37b4081cb2"],
  "linux-x64": ["x86_64-unknown-linux-gnu", "741ff1f5742c5a4a25d2f829e8395355e43f7a5ae2ebc6368e9ae2df0efb69cf"],
  "win32-x64": ["x86_64-pc-windows-msvc", "5049375aa2a5162f132b2c1cb992e25d42d47d934cab8c174dbe6f60973dcc12"],
};

async function resolveUv() {
  if (spawnSync("uv", ["--version"]).status === 0) return "uv";
  const platform = `${process.platform}-${process.arch}`;
  if (!releases[platform]) throw Error(`Install uv for ${platform} before running this skill.`);
  const [target, expected] = releases[platform];
  const windows = process.platform === "win32";
  const cache = join(process.env.XDG_CACHE_HOME || join(homedir(), ".cache"),
                     "lets-drawing", version, target);
  const name = windows ? "uv.exe" : "uv";
  const binary = join(cache, name);
  if (existsSync(binary)) return binary;
  mkdirSync(cache, {recursive: true});
  const tmp = mkdtempSync(join(cache, "install-"));
  try {
    const archive = `uv-${target}.${windows ? "zip" : "tar.gz"}`;
    const url = `https://github.com/astral-sh/uv/releases/download/${version}/${archive}`;
    const response = await fetch(url);
    if (!response.ok) throw Error(`${url} returned HTTP ${response.status}`);
    const data = Buffer.from(await response.arrayBuffer());
    if (createHash("sha256").update(data).digest("hex") !== expected) {
      throw Error("uv archive checksum mismatch");
    }
    writeFileSync(join(tmp, archive), data);
    const result = spawnSync("tar", ["-xf", archive], {cwd: tmp, stdio: "inherit"});
    if (result.status !== 0) throw result.error || Error("Could not unpack uv");
    renameSync(join(tmp, windows ? "" : `uv-${target}`, name), binary);
  } finally {
    rmSync(tmp, {recursive: true, force: true});
  }
  return binary;
}

const scripts = dirname(fileURLToPath(import.meta.url));
const child = spawnSync(await resolveUv(), [
  "run", "--no-project", "--python", "3.12", "--with-requirements",
  join(scripts, "requirements.txt"), "python", "-B", join(scripts, "main.py"),
  ...process.argv.slice(2),
], {stdio: "inherit"});
if (child.error) throw child.error;
process.exitCode = child.status ?? 1;
