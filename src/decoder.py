"""Motor de constrained decoding mediante máscaras de logits (-inf)."""
import json
import re
from typing import Any
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, PrivateAttr
from llm_sdk import Small_LLM_Model
from src.models import FunctionCallResult, FunctionDefinition

MAX_CHOICE_TOKENS = 30
MAX_NUMBER_TOKENS = 25
MAX_STRING_TOKENS = 60
NUMBER_TOKEN = re.compile(r"^[0-9.\-]+$")


def _byte_decoder() -> dict[str, int]:
    """Inversa de la tabla byte->carácter del BPE a nivel de bytes."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(printable, chars)}


class ConstrainedDecoder(BaseModel):
    """Genera llamadas a funciones restringiendo los logits token a token."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    functions: list[FunctionDefinition]
    model: Small_LLM_Model
    id_to_text: dict[int, str]
    use_chat_format: bool = False

    _text_to_id: dict[str, int] = PrivateAttr(default_factory=dict)
    _string_ok: NDArray[np.bool_] = PrivateAttr()
    _close_ok: NDArray[np.bool_] = PrivateAttr()
    _starts_space: NDArray[np.bool_] = PrivateAttr()
    _number_tokens: list[tuple[int, str]] = PrivateAttr(default_factory=list)
    _end_cache: dict[str, NDArray[np.int64]] = PrivateAttr(
        default_factory=dict
    )

    @classmethod
    def create(
        cls, functions: list[FunctionDefinition]
    ) -> "ConstrainedDecoder":
        """Carga el modelo y construye la tabla ID -> texto real."""
        llm = Small_LLM_Model()
        with open(llm.get_path_to_vocab_file(), encoding="utf-8") as f:
            raw_vocab: dict[str, int] = json.load(f)

        decoder = _byte_decoder()
        id_to_text: dict[int, str] = {}
        for token, token_id in raw_vocab.items():
            try:
                raw = bytes(decoder[ch] for ch in token)
                text = raw.decode("utf-8")
            except (KeyError, UnicodeDecodeError):
                continue
            if text:
                id_to_text[int(token_id)] = text
        return cls(functions=functions, model=llm, id_to_text=id_to_text)

    def model_post_init(self, __context: Any) -> None:
        """Precalcula, una sola vez, las categorías de tokens."""
        size = max(self.id_to_text) + 1
        self._string_ok = np.zeros(size, dtype=np.bool_)
        self._close_ok = np.zeros(size, dtype=np.bool_)
        self._starts_space = np.zeros(size, dtype=np.bool_)
        for token_id, text in self.id_to_text.items():
            self._text_to_id[text] = token_id
            if NUMBER_TOKEN.match(text):
                self._number_tokens.append((token_id, text))
            if text.startswith('"'):
                self._close_ok[token_id] = True
            elif '"' not in text and not any(ord(c) < 32 for c in text):
                self._string_ok[token_id] = True
                self._starts_space[token_id] = text.startswith(" ")

    # ------------------------------------------------------------------
    # Utilidades de bajo nivel
    # ------------------------------------------------------------------
    def _encode(self, text: str) -> list[int]:
        """Transforma texto en una lista plana de IDs enteros."""
        encoded: Any = self.model.encode(text)
        flat: list[int] = encoded.tolist()[0]
        return [int(x) for x in flat]

    def _get_logits(self, input_ids: list[int]) -> NDArray[np.float64]:
        """Obtiene las puntuaciones crudas del siguiente token."""
        raw: Any = self.model.get_logits_from_input_ids(input_ids)
        return np.array(raw, dtype=np.float64)

    def _pick(
        self, current_ids: list[int], allowed: NDArray[np.int64]
    ) -> int:
        """Elige el mejor token entre los permitidos (el resto, -inf).

        Si solo hay un candidato, no hace falta consultar al modelo.
        """
        if len(allowed) == 0:
            raise ValueError("No hay ningún token válido en este paso.")
        if len(allowed) == 1:
            return int(allowed[0])
        logits = self._get_logits(current_ids)
        allowed = allowed[allowed < len(logits)]
        masked = np.full(logits.shape, -np.inf)
        masked[allowed] = logits[allowed]
        return int(np.argmax(masked))

    def _end_ids(self, delimiter: str) -> NDArray[np.int64]:
        """IDs de los tokens que empiezan por el delimitador (cacheado)."""
        cached = self._end_cache.get(delimiter)
        if cached is None:
            cached = np.array(
                [t for t, x in self.id_to_text.items()
                 if x.startswith(delimiter)],
                dtype=np.int64,
            )
            self._end_cache[delimiter] = cached
        return cached

    # ------------------------------------------------------------------
    # Prompt
    # ------------------------------------------------------------------
    def _rules(self) -> str:
        """Reglas generales sobre cómo rellenar los argumentos."""
        return (
            "Rules for arguments:\n"
            "- Copy each value from the user's request exactly as written.\n"
            "- A regex argument must be a general regular expression that "
            "matches the whole category the user describes (for example "
            "\\s+ for whitespace or [A-Z] for capital letters), not the "
            "specific characters that appear in the text.\n"
            "- A replacement argument is the exact text that will be "
            "written into the result (for example the character - and "
            "not the word dash).\n"
        )

    def _build_base_prompt(self, user_prompt: str) -> str:
        """Construye el contexto que lee el modelo antes de generar."""
        fn_lines = []
        for fn in self.functions:
            params = ", ".join(
                f"{k}: {v.type}" for k, v in fn.parameters.items()
            )
            fn_lines.append(f"- {fn.name}({params}): {fn.description}")
        catalog = "Available functions:\n" + "\n".join(fn_lines) + "\n\n"

        if not self.use_chat_format:
            return (
                catalog + self._rules() + f'\nUser: "{user_prompt}"\n'
                'JSON:\n{"name": "'
            )

        system = (
            "You convert a user request into a single function call, "
            'written as JSON with the keys "name" and "parameters".\n\n'
            + catalog + self._rules()
        )
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            '{"name": "'
        )

    # ------------------------------------------------------------------
    # Generación restringida
    # ------------------------------------------------------------------
    def _choose_from_list(
        self, current_ids: list[int], options: list[str]
    ) -> str:
        """Genera exactamente una de las opciones dadas.

        Parte de las opciones y no del vocabulario: un token es válido si
        su texto es un prefijo de lo que falta por escribir de alguna
        opción. Solo se miran los prefijos, no los 150 000 tokens.
        """
        written = ""
        for _ in range(MAX_CHOICE_TOKENS):
            remaining = [
                o[len(written):] for o in options
                if o.startswith(written) and len(o) > len(written)
            ]
            if not remaining:
                break
            candidates: set[int] = set()
            for rest in remaining:
                for k in range(1, len(rest) + 1):
                    token_id = self._text_to_id.get(rest[:k])
                    if token_id is not None:
                        candidates.add(token_id)
            allowed = np.array(sorted(candidates), dtype=np.int64)
            best = self._pick(current_ids, allowed)
            current_ids.append(best)
            written += self.id_to_text[best]
        return written

    @staticmethod
    def _is_valid_number_prefix(text: str) -> bool:
        """Comprueba si el texto acumulado es un prefijo numérico válido."""
        if not text:
            return False
        if text == "-":
            return True
        if text.startswith("-"):
            text = text[1:]
        if text.count(".") > 1 or text.startswith("."):
            return False
        return all(c.isdigit() or c == "." for c in text)

    def _extract_number(
        self, current_ids: list[int], delimiter: str
    ) -> float:
        """Genera un número; termina cuando el modelo elige el delimitador."""
        written = ""
        end_ids = self._end_ids(delimiter)
        end_set = set(int(x) for x in end_ids)
        size = len(self._string_ok)
        for _ in range(MAX_NUMBER_TOKENS):
            allowed_mask = np.zeros(size, dtype=np.bool_)
            for token_id, text in self._number_tokens:
                if self._is_valid_number_prefix(written + text):
                    allowed_mask[token_id] = True
            if written and written[-1].isdigit():
                allowed_mask[end_ids] = True
            best = self._pick(current_ids, np.flatnonzero(allowed_mask))
            if best in end_set:
                break
            current_ids.append(best)
            written += self.id_to_text[best]
        written = written.rstrip(".")
        if written in ("", "-"):
            return 0.0
        return float(written)

    @staticmethod
    def _unescape(text: str) -> str:
        """Interpreta los escapes JSON del texto generado."""
        try:
            return str(json.loads(f'"{text}"'))
        except json.JSONDecodeError:
            return text

    def _extract_string(self, current_ids: list[int]) -> str:
        """Genera el contenido de un string hasta que el modelo cierra."""
        written = ""
        for _ in range(MAX_STRING_TOKENS):
            allowed_mask = self._string_ok.copy()
            if not written:
                allowed_mask &= ~self._starts_space
            trailing = len(written) - len(written.rstrip("\\"))
            if trailing % 2 == 0:
                allowed_mask |= self._close_ok
            best = self._pick(current_ids, np.flatnonzero(allowed_mask))
            text = self.id_to_text[best]
            if text.startswith('"'):
                break
            current_ids.append(best)
            written += text
        return self._unescape(written)

    # ------------------------------------------------------------------
    # Punto de entrada
    # ------------------------------------------------------------------
    def decode_prompt(self, user_prompt: str) -> FunctionCallResult:
        """Convierte una petición en una llamada a función validada."""
        current_ids = self._encode(self._build_base_prompt(user_prompt))

        names = [fn.name for fn in self.functions]
        chosen_name = self._choose_from_list(current_ids, names)
        fn_def = next(
            (fn for fn in self.functions if fn.name == chosen_name), None
        )
        if fn_def is None:
            raise ValueError(f"Función no válida generada: {chosen_name!r}")
        current_ids.extend(self._encode('", "parameters": {'))

        params: dict[str, int | float | str | bool] = {}
        items = list(fn_def.parameters.items())
        for idx, (p_name, p_spec) in enumerate(items):
            delimiter = "}" if idx == len(items) - 1 else ","
            lead = "" if idx == 0 else " "

            if p_spec.type == "string":
                current_ids.extend(self._encode(f'{lead}"{p_name}": "'))
                params[p_name] = self._extract_string(current_ids)
                current_ids.extend(self._encode(f'"{delimiter}'))
            elif p_spec.type == "number":
                current_ids.extend(self._encode(f'{lead}"{p_name}": '))
                params[p_name] = self._extract_number(current_ids, delimiter)
                current_ids.extend(self._encode(delimiter))
            elif p_spec.type == "boolean":
                current_ids.extend(self._encode(f'{lead}"{p_name}": '))
                chosen = self._choose_from_list(
                    current_ids, ["true", "false"]
                )
                params[p_name] = chosen == "true"
                current_ids.extend(self._encode(delimiter))

        return FunctionCallResult(
            prompt=user_prompt, name=chosen_name, parameters=params
        )
