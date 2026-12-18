import typer

cli = typer.Typer(help="EGSIS CLI")


@cli.callback(invoke_without_command=True)
def default(ctx: typer.Context):
    if ctx.invoked_subcommand is None:
        hello_world()


@cli.command()
def hello_world():
    print("Hello world!")


@cli.command()
def web(
    host: str = typer.Option("127.0.0.1", help="Host para o servidor web"),
    port: int = typer.Option(8877, help="Porta do servidor web"),
    reload: bool = typer.Option(False, help="Ativa auto-reload para desenvolvimento"),
):
    """Inicia a interface web interativa do EGSIS (requer extras [web])."""
    try:
        import uvicorn
    except ImportError as exc:
        typer.echo(
            "Dependencias web nao instaladas. Instale com: pdm install -G web (ou pip install egsis[web])",
            err=True,
        )
        raise typer.Exit(code=1) from exc

    uvicorn.run("egsis.web.app:app", host=host, port=port, reload=reload)
