class Sstem < Formula
  desc "Agent-first CLI that splits songs into stems"
  homepage "https://github.com/ngtongsheng/sstem"
  version "0.3.0"
  license any_of: ["MIT", "Apache-2.0"]

  depends_on "deno"
  depends_on "yt-dlp"

  on_macos do
    depends_on arch: :arm64

    url "https://github.com/ngtongsheng/sstem/releases/download/v0.3.0/sstem-packaged-aarch64-apple-darwin.tar.gz"
    sha256 "5e254e749533ddd83331a0397b74e1ea5488d2d02dfc8d83fff9fb069a1d3241"
  end

  on_linux do
    depends_on arch: :x86_64

    url "https://github.com/ngtongsheng/sstem/releases/download/v0.3.0/sstem-packaged-x86_64-unknown-linux-gnu.tar.gz"
    sha256 "25cbdbf20547d07c09abb09c13af3d3aa53c11f399ce2050e5e5e880c30ad011"
  end

  def install
    bin.install "sstem"
    pkgshare.install "SKILL.md", "THIRD-PARTY-NOTICES.md"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/sstem --version")
  end
end
