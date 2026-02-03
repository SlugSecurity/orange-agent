{
	description = "orange-agent - interactive voice agent with voice cloning";

	inputs = {
		nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
	};

	outputs = { self, nixpkgs }:
		let
			system = "x86_64-linux";
			pkgs = import nixpkgs {
				inherit system;
				config = {
					allowUnfree = true;
					cudaSupport = true;
				};
			};
		in
		{
			devShells.${system}.default = pkgs.mkShell {
				name = "orange-agent";

				buildInputs = with pkgs; [
					python312

					# cuda toolkit for flash-attn compilation and runtime
					cudaPackages.cuda_nvcc
					cudaPackages.cuda_cudart
					cudaPackages.libcublas
					cudaPackages.libcufft
					cudaPackages.libcurand
					cudaPackages.libcusolver
					cudaPackages.libcusparse
					cudaPackages.libcusparse_lt
					cudaPackages.libcufile
					cudaPackages.cuda_cupti
					cudaPackages.cudnn
					cudaPackages.nccl

					# build tools for native extensions
					gcc
					cmake
					ninja

					# audio/media libs
					sox
					ffmpeg
					portaudio
					libsndfile
					libopus

					# pipewire/pulse control
					pulseaudio

					# tools
					ollama
					ruff
					uv
				];

				shellHook = ''
					export CUDA_HOME="${pkgs.cudaPackages.cuda_nvcc}"

					export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [
						"/run/opengl-driver"
						pkgs.stdenv.cc.cc.lib
						pkgs.cudaPackages.cuda_cudart
						pkgs.cudaPackages.libcublas
						pkgs.cudaPackages.libcufft
						pkgs.cudaPackages.libcurand
						pkgs.cudaPackages.libcusolver
						pkgs.cudaPackages.libcusparse
						pkgs.cudaPackages.libcusparse_lt
						pkgs.cudaPackages.libcufile
						pkgs.cudaPackages.cuda_cupti
						pkgs.cudaPackages.cudnn
						pkgs.cudaPackages.nccl
						pkgs.zlib
						pkgs.portaudio
						pkgs.libsndfile
						pkgs.sox
						pkgs.libopus
					]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

					export TORCH_CUDA_ARCH_LIST="8.9"
					export MAX_JOBS="4"

					if [ ! -d .venv ]; then
						echo "creating python 3.12 venv..."
						${pkgs.python312}/bin/python -m venv .venv
					fi
					source .venv/bin/activate

					uv pip install -q -r requirements.txt
					uv pip install -q -e .
				'';
			};
		};
}
