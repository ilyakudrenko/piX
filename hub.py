# pi_hub.py
# HUB: UTF-8/bytes -> digits-only (0–9) and tools to plug a π TXT file + dataset.
# Внутри — НАДЕЖНАЯ БЕЗ-ПОТЕРНАЯ радикс-конверсия base-2 -> base-10
# Формат: [LEN (12 десятичных цифр)] + [DECIMAL_BODY]
# Позже легко подменить “двигатель” на ANS (radix=10), API не менять.

from __future__ import annotations
from typing import Optional, Iterable, Tuple, Generator, BinaryIO
import os

DEFAULT_LEN_PREFIX_DIGITS = 12

# ---------- БАЗОВЫЕ ПРЕОБРАЗОВАТЕЛИ (0/1 -> 0-9 через big-int конверсию) ----------

def encode_bytes_to_digits(data: bytes, length_prefix_digits: int = DEFAULT_LEN_PREFIX_DIGITS) -> str:
    """
    Байты -> только цифры 0–9 (строка).
    Формат: [LEN (fixed, десятичный префикс)] + [десятичная запись большого целого из байтов (big-endian)].
    """
    nbytes = len(data)
    header = f"{nbytes:0{length_prefix_digits}d}"
    N = int.from_bytes(data, "big", signed=False) if nbytes > 0 else 0
    body = "0" if N == 0 else str(N)
    return header + body

def decode_digits_to_bytes(digits_str: str, length_prefix_digits: int = DEFAULT_LEN_PREFIX_DIGITS) -> bytes:
    """
    Обратное преобразование: цифры 0–9 -> байты (точно без потерь).
    """
    s = digits_str.strip()
    if len(s) < length_prefix_digits:
        raise ValueError("Input too short for length prefix")
    nbytes = int(s[:length_prefix_digits])
    body = s[length_prefix_digits:] or "0"
    N = int(body, 10)
    return N.to_bytes(nbytes, "big", signed=False) if nbytes > 0 else b""

def encode_text_to_digits(text: str, length_prefix_digits: int = DEFAULT_LEN_PREFIX_DIGITS) -> str:
    return encode_bytes_to_digits(text.encode("utf-8"), length_prefix_digits)

def decode_digits_to_text(digits_str: str, length_prefix_digits: int = DEFAULT_LEN_PREFIX_DIGITS) -> str:
    return decode_digits_to_bytes(digits_str, length_prefix_digits).decode("utf-8")

# ---------- УТИЛИТЫ ДЛЯ π-ФАЙЛА (фильтрация и потоковый поиск) ----------

def iter_pi_digits(path: str, chunk_size: int = 1_000_000) -> Generator[str, None, None]:
    """
    Ленивая итерация по π-файлу: выдаём только цифры 0–9 (удаляем пробелы, переводы строк, запятые и т.п.).
    Не держим всё в памяти.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            # Оставляем только 0–9
            yield "".join(ch for ch in chunk if "0" <= ch <= "9")

def kmp_build(pattern: str) -> list[int]:
    """
    Префикс-функция (LPS) для KMP.
    """
    lps = [0]*len(pattern)
    j = 0
    for i in range(1, len(pattern)):
        while j > 0 and pattern[i] != pattern[j]:
            j = lps[j-1]
        if pattern[i] == pattern[j]:
            j += 1
            lps[i] = j
    return lps

def streaming_kmp_search_in_file(pi_path: str, pattern: str, report_limit: int = 10) -> list[int]:
    """
    Потоковый KMP-поиск подстроки pattern в огромном π-файле.
    Возвращает первые report_limit позиций (0-based) в последовательности цифр.
    """
    if not pattern:
        return []
    lps = kmp_build(pattern)
    res: list[int] = []
    j = 0        # указатель по pattern
    pos = 0      # глобальная позиция по «очищенным» цифрам π
    for digits_chunk in iter_pi_digits(pi_path):
        for c in digits_chunk:
            while j > 0 and c != pattern[j]:
                j = lps[j-1]
            if c == pattern[j]:
                j += 1
                if j == len(pattern):
                    # найдено в позиции (pos - len(pattern) + 1)
                    res.append(pos - len(pattern) + 1)
                    if len(res) >= report_limit:
                        return res
                    j = lps[j-1]
            pos += 1
    return res

# ---------- HUB ----------

class PiHub:
    """
    HUB-класс: подключаем π-файл и dataset, получаем поток цифр, ищем в π, декодируем обратно.
    """
    def __init__(self, length_prefix_digits: int = DEFAULT_LEN_PREFIX_DIGITS):
        self.length_prefix_digits = length_prefix_digits
        self.pi_path: Optional[str] = None
        self.dataset_path: Optional[str] = None
        self._dataset_digits: Optional[str] = None

    def attach_pi_file(self, path: str) -> None:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"π file not found: {path}")
        self.pi_path = path

    def attach_dataset_file(self, path: str) -> None:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"dataset file not found: {path}")
        self.dataset_path = path

    def dataset_to_digits(self, assume_text_utf8: bool = True) -> str:
        """
        Читает dataset и переводит в цифры 0–9.
        - assume_text_utf8=True: читаем как UTF-8 текст (обычно твои DATASET-ы именно такие).
        - False: читаем как бинарь (без декодирования).
        """
        if self.dataset_path is None:
            raise RuntimeError("Attach dataset first via attach_dataset_file(...)")
        if assume_text_utf8:
            with open(self.dataset_path, "r", encoding="utf-8") as f:
                text = f.read()
            digits = encode_text_to_digits(text, self.length_prefix_digits)
        else:
            with open(self.dataset_path, "rb") as f:
                data = f.read()
            digits = encode_bytes_to_digits(data, self.length_prefix_digits)
        self._dataset_digits = digits
        return digits

    def get_dataset_digits(self) -> str:
        if self._dataset_digits is None:
            raise RuntimeError("Call dataset_to_digits() first.")
        return self._dataset_digits

    def search_in_pi(self, report_limit: int = 5) -> list[int]:
        """
        Находит первые report_limit вхождений dataset-цифр в π.
        Возвращает список начальных индексов (0-based) в «очищенной» последовательности π-цифр.
        """
        if self.pi_path is None:
            raise RuntimeError("Attach π file first via attach_pi_file(...)")
        if self._dataset_digits is None:
            raise RuntimeError("Call dataset_to_digits() first.")
        # Ищем только «тело» без префикса длины — так обычно удобнее искать.
        pattern = self._dataset_digits[self.length_prefix_digits:]
        return streaming_kmp_search_in_file(self.pi_path, pattern, report_limit=report_limit)

    def digits_to_text(self, digits_str: Optional[str] = None) -> str:
        """
        Декодирует цифро-строку в UTF-8.
        Если digits_str=None — берёт текущий self._dataset_digits.
        """
        s = self._dataset_digits if digits_str is None else digits_str
        if s is None:
            raise RuntimeError("No digits provided")
        return decode_digits_to_text(s, self.length_prefix_digits)

    def digits_to_bytes(self, digits_str: Optional[str] = None) -> bytes:
        s = self._dataset_digits if digits_str is None else digits_str
        if s is None:
            raise RuntimeError("No digits provided")
        return decode_digits_to_bytes(s, self.length_prefix_digits)

# ---------- ПРИМЕР ИСПОЛЬЗОВАНИЯ ----------
if __name__ == "__main__":
    # 1) Синтетическая проверка
    msg = "Привет, мир! 🌍 0123456789"
    digits = encode_text_to_digits(msg)
    back = decode_digits_to_text(digits)
    print("[self-test] ok:", msg == back, "digits_len:", len(digits))

    # 2) HUB демо (замени пути на свои)
    # hub = PiHub()
    # hub.attach_pi_file("/path/to/pi.txt")         # TXT с цифрами π (могут быть пробелы/переводы строк — не страшно)
    # hub.attach_dataset_file("/path/to/data.txt")  # UTF-8
    # ds_digits = hub.dataset_to_digits(assume_text_utf8=True)
    # print("dataset digits (preview):", ds_digits[:100], "...")
    # hits = hub.search_in_pi(report_limit=3)
    # print("first hits in π:", hits)
