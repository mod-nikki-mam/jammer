let
  pkgs = import <nixpkgs> { config.allowUnfree = true; };
in
pkgs.mkShell {
  packages = with pkgs; [
    (python313.withPackages (
      p: with p; [
        ipython
        numpy
        sounddevice
        scipy
      ]
    ))
  ];
}
