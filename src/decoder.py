import json
from typing import Any
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

try:
    from llm_sdk import Small_LLM_Model
except ImportError:
    from llm_sdk.llm_sdk import Small_LLM_Model  # type: ignore[no-redef]

from src.models import FunctionCallResult, FunctionDefinition


class ConstrainedDecoder(BaseModel):
    """Motor de Constrained Decoding mediante máscaras de logits (-inf)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    functions: list[FunctionDefinition]
    model: Small_LLM_Model
    id_to_text: dict[int, str]

    @classmethod
    def create(
        cls, functions: list[FunctionDefinition]
    ) -> "ConstrainedDecoder":
        """Inicializa el modelo y construye el mapa inverso de vocab.json."""
        llm = Small_LLM_Model()
        vocab_path = llm.get_path_to_vocab_file()

        with open(vocab_path, "r", encoding="utf-8") as f:
            raw_vocab: dict[str, int] = json.load(f)

        clean_vocab: dict[int, str] = {}
        for token_str, token_id in raw_vocab.items():
            clean_str = token_str.replace("Ġ", " ").replace("Ċ", "\n")
            clean_vocab[int(token_id)] = clean_str

        return cls(functions=functions, model=llm, id_to_text=clean_vocab)

    def _encode(self, text: str) -> list[int]:
        """Transforma texto en una lista plana de token IDs enteros."""
        encoded: Any = self.model.encode(text)
        flat_list: list[int] = encoded.tolist()[0]
        return [int(x) for x in flat_list]

    def _get_logits(self, input_ids: list[int]) -> NDArray[np.float64]:
        """Obtiene el vector de puntuaciones crudas para el siguiente token."""
        raw_logits: Any = self.model.get_logits_from_input_ids(input_ids)
        return np.array(raw_logits, dtype=np.float64)

    def _build_base_prompt(self, user_prompt: str) -> str:
        """Construye el contexto con el catálogo de funciones y el prompt."""
        lines = ["Available functions:"]
        for fn in self.functions:
            params = ", ".join(
                f"{k}: {v.type}" for k, v in fn.parameters.items()
            )
            lines.append(f"- {fn.name}({params}): {fn.description}")

        lines.append(f'\nUser: "{user_prompt}"')
        lines.append('JSON:\n{"name": "')
        return "\n".join(lines)

    def _choose_from_list(
        self, current_ids: list[int], options: list[str]
    ) -> str:
        """Restringe los logits para que solo pueda generar una opción dada."""
        written = ""
        for _ in range(30):
            logits = self._get_logits(current_ids)
            mask = np.full_like(logits, -np.inf)

            for token_id, token_str in self.id_to_text.items():
                if not token_str:
                    continue
                candidate = written + token_str
                if any(opt.startswith(candidate) for opt in options):
                    mask[token_id] = logits[token_id]

            best_id = int(np.argmax(mask))
            piece = str(self.model.decode([best_id]))

            current_ids.append(best_id)
            written += piece

            if written in options:
                longer = [
                    o for o in options if o != written and o.startswith(written)
                ]
                if not longer:
                    break

        return written

    def _extract_number(
        self, current_ids: list[int], delimiter: str
    ) -> int | float:
        """Restringe los logits a dígitos válidos y el delimitador de cierre."""
        written = ""
        for _ in range(25):
            logits = self._get_logits(current_ids)
            mask = np.full_like(logits, -np.inf)
            has_digit = any(c.isdigit() for c in written)

            for token_id, token_str in self.id_to_text.items():
                if not token_str:
                    continue

                is_end = (
                    has_digit
                    and written[-1].isdigit()
                    and token_str == delimiter
                )
                if is_end:
                    mask[token_id] = logits[token_id]
                    continue

                if " " in token_str and written != "":
                    continue

                candidate = written + token_str.strip()
                if self._is_valid_number_prefix(candidate):
                    mask[token_id] = logits[token_id]

            best_id = int(np.argmax(mask))
            piece = str(self.model.decode([best_id]))

            if piece == delimiter:
                break

            current_ids.append(best_id)
            written += piece.strip()

        return float(written) if "." in written else int(written)

    @staticmethod
    def _is_valid_number_prefix(text: str) -> bool:
        """Comprueba si el string acumulado es un prefijo numérico válido."""
        if not text:
            return False
        if text == "-":
            return True
        if text.startswith("-"):
            text = text[1:]
        if text.count(".") > 1 or text.startswith("."):
            return False
        return all(c.isdigit() or c == "." for c in text)

    def _extract_string(self, current_ids: list[int]) -> str:
        """Permite generar caracteres de un string JSON hasta cerrar con '\"'."""
        written = ""
        for _ in range(40):
            logits = self._get_logits(current_ids)
            mask = np.full_like(logits, -np.inf)

            for token_id, token_str in self.id_to_text.items():
                if not token_str or "\n" in token_str or "\r" in token_str:
                    continue

                if written == "" and token_str.startswith(" "):
                    continue

                if '"' in token_str:
                    if len(written) > 0 and token_str == '"':
                        mask[token_id] = logits[token_id]
                else:
                    mask[token_id] = logits[token_id]

            best_id = int(np.argmax(mask))
            piece = str(self.model.decode([best_id]))

            if piece == '"':
                break

            current_ids.append(best_id)
            written += piece

        return written

    def decode_prompt(self, user_prompt: str) -> FunctionCallResult:
        """Ejecuta la máquina de estados por huecos para un prompt dado."""
        base_text = self._build_base_prompt(user_prompt)
        current_ids = self._encode(base_text)

        valid_names = [fn.name for fn in self.functions]
        chosen_name = self._choose_from_list(current_ids, valid_names)

        fn_def = next(fn for fn in self.functions if fn.name == chosen_name)
        current_ids.extend(self._encode('", "parameters": {'))

        extracted_params: dict[str, int | float | str | bool] = {}
        param_items = list(fn_def.parameters.items())

        for idx, (p_name, p_spec) in enumerate(param_items):
            is_last = idx == len(param_items) - 1
            delimiter = "}" if is_last else ","
            lead = "" if idx == 0 else " "

            if p_spec.type == "string":
                current_ids.extend(self._encode(f'{lead}"{p_name}": "'))
                val_str = self._extract_string(current_ids)
                extracted_params[p_name] = val_str
                current_ids.extend(self._encode(f'"{delimiter}'))

            elif p_spec.type == "number":
                current_ids.extend(self._encode(f'{lead}"{p_name}": '))
                val_num = self._extract_number(current_ids, delimiter)
                extracted_params[p_name] = val_num
                current_ids.extend(self._encode(delimiter))

            elif p_spec.type == "boolean":
                current_ids.extend(self._encode(f'{lead}"{p_name}": '))
                val_bool = self._choose_from_list(
                    current_ids, ["true", "false"]
                )
                extracted_params[p_name] = val_bool == "true"
                current_ids.extend(self._encode(delimiter))

        return FunctionCallResult(
            prompt=user_prompt,
            name=chosen_name,
            parameters=extracted_params,
        )
