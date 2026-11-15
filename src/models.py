import json
from pathlib import Path
from typing import Literal
from pydantic import BaseModel


class PromptItem(BaseModel):
    """Representa una pregunta individual de function_calling_tests.json."""

    prompt: str


class ParameterSpec(BaseModel):
    """Define el tipo permitido para un argumento o retorno de función."""

    type: Literal["number", "string", "boolean"]


class FunctionDefinition(BaseModel):
    """Esquema completo de una herramienta de functions_definition.json."""

    name: str
    description: str
    parameters: dict[str, ParameterSpec]
    returns: ParameterSpec


class FunctionCallResult(BaseModel):
    """Estructura validada para cada resultado del JSON de salida."""

    prompt: str
    name: str
    parameters: dict[str, int | float | str | bool]


def load_functions(file_path: str | Path) -> list[FunctionDefinition]:
    """Lee y valida la lista de funciones desde un archivo JSON."""
    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if not isinstance(raw_data, list):
        raise ValueError("functions_definition debe ser una lista JSON [ ].")

    functions: list[FunctionDefinition] = []
    for item in raw_data:
        if not isinstance(item, dict):
            raise ValueError("Cada función debe ser un objeto JSON { }.")
        functions.append(FunctionDefinition(**item))

    if not functions:
        raise ValueError("La lista de funciones no puede estar vacía.")

    return functions


def load_prompts(file_path: str | Path) -> list[PromptItem]:
    """Lee y valida la lista de prompts de prueba desde un archivo JSON."""
    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if not isinstance(raw_data, list):
        raise ValueError("El archivo de entrada debe ser una lista JSON [ ].")

    prompts: list[PromptItem] = []
    for item in raw_data:
        if not isinstance(item, dict):
            raise ValueError("Cada prompt debe ser un objeto JSON { }.")
        prompts.append(PromptItem(**item))

    return prompts


def save_results(
    results: list[FunctionCallResult], file_path: str | Path
) -> None:
    """Vuelca la lista de resultados validados al archivo JSON de salida."""
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = [res.model_dump() for res in results]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
