import argparse
import json
import sys
from pathlib import Path
from pydantic import BaseModel, ValidationError

from src.decoder import ConstrainedDecoder
from src.models import (
    FunctionCallResult,
    load_functions,
    load_prompts,
    save_results,
)


class CLIConfig(BaseModel):
    """Almacena y valida las rutas de configuración pasadas por CLI."""

    functions_definition: Path
    input_file: Path
    output_file: Path


def parse_args() -> CLIConfig:
    """Parsea los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Call Me Maybe: Constrained Decoding Engine."
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=Path("data/input/functions_definition.json"),
        help="Ruta al archivo JSON de definiciones de funciones.",
    )
    parser.add_argument(
        "--input",
        dest="input_file",
        type=Path,
        default=Path("data/input/function_calling_tests.json"),
        help="Ruta al archivo JSON con los prompts de entrada.",
    )
    parser.add_argument(
        "--output",
        dest="output_file",
        type=Path,
        default=Path("data/output/function_calling_results.json"),
        help="Ruta donde se guardará el archivo JSON de salida.",
    )

    args = parser.parse_args()
    return CLIConfig(
        functions_definition=args.functions_definition,
        input_file=args.input_file,
        output_file=args.output_file,
    )


def main() -> int:
    """Coordina la carga, la decodificación restringida y el guardado."""
    config = parse_args()

    try:
        functions = load_functions(config.functions_definition)
        prompts = load_prompts(config.input_file)
    except FileNotFoundError as err:
        msg = f"Error: Archivo no encontrado -> {err.filename}"
        print(msg, file=sys.stderr)
        return 1
    except json.JSONDecodeError as err:
        msg = f"Error: JSON mal formado -> {err}"
        print(msg, file=sys.stderr)
        return 1
    except (ValidationError, ValueError) as err:
        print(f"Error de validación en los datos:\n{err}", file=sys.stderr)
        return 1

    try:
        decoder = ConstrainedDecoder.create(functions)
        results: list[FunctionCallResult] = []

        for item in prompts:
            print(f"-> Prompt: {repr(item.prompt)}")
            result = decoder.decode_prompt(item.prompt)
            print(f"   Output: {result.model_dump()}")
            results.append(result)

        save_results(results, config.output_file)
        print(f"Guardado con éxito en: {config.output_file}")
    except Exception as err:
        print(f"Error durante la ejecución: {err}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
