{
  ...
}:
{
  languages.python = {
    enable = true;
    venv.enable = true;
    uv = {
      enable = true;
      sync.enable = true;
    };
  };

  processes = {
    serve.exec = "uv run --with jupyter jupyter lab";
  };
}
