import zlib
from datasets import load_dataset

# --- 0) Вспомогательная функция: привести текст к корректному UTF-8 ---
def to_utf8(s: str) -> str:
    """Преобразует строку в UTF-8, удаляя некорректные символы."""
    return s.encode("utf-8", errors="ignore").decode("utf-8")

# --- 1) Загрузка числа π из файла ---
def load_pi_digits(path: str = "CORE.txt", limit: int | None = None) -> str:
    """
    Читает число π из текстового файла (без перевода строк).
    Если указан limit, возвращает только первые limit символов.
    """
    with open(path, "r", encoding="utf-8") as f:
        s = f.read()
    s = s.replace("\n", "").replace("\r", "")
    return s if limit is None else s[:limit]

# --- 2) Построение индекса всех k-грамм длиной k_min ---
def build_k_index(pi_digits: str, k: int = 8, max_positions_per_key: int = 64) -> dict[str, list[int]]:
    """
    Строит словарь для всех подстрок длины k в строке pi_digits.
    Возвращает словарь: подстрока -> список позиций (ограничено max_positions_per_key на подстроку).
    """
    idx = {}
    n = len(pi_digits)
    for i in range(0, n - k + 1):
        key = pi_digits[i:i+k]
        if key in idx:
            # Добавляем позицию, если ещё не достигнут лимит на ключ
            if len(idx[key]) < max_positions_per_key:
                idx[key].append(i)
        else:
            idx[key] = [i]
    return idx

# --- 3) Жадный поиск совпадений для кодирования ---
def greedy_encode(pi_digits: str, dec_stream: str, k_min: int = 8, k_try_max: int = 32, prebuilt_index: dict[str, list[int]] | None = None) -> list[tuple[int, int]]:
    """
    Кодирует десятичную строку dec_stream, возвращая список блоков [(start, length), ...],
    где каждый блок указывает на совпадающую подстроку в числе π (start>=0) или (-1,length) для символов без совпадения.
      - k_min: минимальная длина совпадения для использования (иначе символ идёт как fallback).
      - k_try_max: макс. длина, на которую пытаемся расширить совпадение сверх k_min.
      - prebuilt_index: опционально заранее построенный индекс k_min-грамм по pi_digits, чтобы не строить для каждого вызова.
    """
    # Используем готовый индекс или строим новый при необходимости
    k_idx = prebuilt_index if prebuilt_index is not None else build_k_index(pi_digits, k=k_min)
    res = []
    i = 0
    N = len(dec_stream)
    P = len(pi_digits)

    while i < N:
        # Берём текущую подстроку длины k_min из непокрытой части dec_stream
        if i + k_min <= N:
            segment = dec_stream[i:i+k_min]
        else:
            segment = dec_stream[i:N]  # последний кусок, если меньше k_min
        best_start, best_len = -1, 0

        # По индексу находим все позиции в π для этой подстроки
        cand_positions = k_idx.get(segment, [])
        # Проверяем каждого кандидата и максимально расширяем совпадение
        for start in cand_positions:
            if start + len(segment) > P:
                continue  # выходим за пределы π
            if pi_digits[start:start+len(segment)] != segment:
                continue  # базовое совпадение не подтвердилось
            # Расширяем совпадение дальше текущего k_min сегмента
            length = len(segment)
            # Пока следующая цифра совпадает и не превышен лимит k_try_max
            while length < k_try_max and i + length < N and start + length < P and pi_digits[start+length] == dec_stream[i+length]:
                length += 1
            if length > best_len:
                best_start, best_len = start, length

        # Если нашли совпадение достаточной длины (>= k_min), используем его
        if best_len >= k_min:
            res.append((best_start, best_len))
            i += best_len
        else:
            # Иначе помечаем один символ как «сырые данные» (fallback)
            res.append((-1, 1))
            i += 1

    return res

# --- 4) Декодер (проверка корректности) ---
def decode_from_blocks(pi_digits: str, blocks: list[tuple[int, int]], original_len: int, fallback_digits: str = "") -> str:
    """
    Восстанавливает десятичную строку по списку блоков.
    Для блоков с start=-1 берёт следующие цифры из fallback_digits.
    Возвращает восстановленную десятичную строку заданной длины original_len.
    """
    out = []
    fb_iter = iter(fallback_digits)
    for start, length in blocks:
        if start >= 0:
            out.append(pi_digits[start:start+length])
        else:
            # Добавляем следующий символ из fallback-последовательности
            try:
                out.append(next(fb_iter))
            except StopIteration:
                out.append("")  # на случай рассинхронизации, сюда обычно не попадём
    return ("".join(out))[:original_len]

# --- 5) Основной код: загрузка датасета и кодирование ---
if __name__ == "__main__":
    # 5.1) Загрузка текстового датасета (набор текстов для обучения модели разговаривать на любые темы)
    # Используем небольшой открытый датасет OpenWebText-10k (10k веб-документов) для примера.
    print("Скачиваем датасет... (может занять время)")
    dataset = load_dataset("stas/openwebtext-10k", split="train")  # при проблемах с интернетом замените на другой источник
    texts = [to_utf8(item["text"]) for item in dataset if item.get("text")]
    print(f"Загружено документов: {len(texts)}")
    if texts:
        sample_text = texts[0].replace("\n", " ")[:200]
        print(f"Пример текста[0]: {sample_text}...")

    # Объединяем все тексты в одну большую строку (разделяя двумя новыми строками)
    full_text = "\n\n".join(texts)
    print(f"Общий объём текста (байт): {len(full_text.encode('utf-8'))}")

    # 5.2) Конвертация текста в десятичный поток цифр (сжатие + преобразование в число)
    print("Конвертация текста в десятичный поток...")
    dec_stream = str(int.from_bytes(zlib.compress(full_text.encode("utf-8"), level=9), "big"))
    print(f"Длина десятичной строки после сжатия: {len(dec_stream)} цифр")

    # 5.3) Загрузка числа π из файла core.txt
    print("Чтение цифр π из файла core.txt...")
    PI_digits = load_pi_digits("CORE.txt", limit=None)  # при необходимости можно указать limit для ограничения объёма
    print(f"Загружено {len(PI_digits)} цифр π")

    # 5.4) Построение индекса для π (по k_min-граммам)
    k_min = 8
    print(f"Строим индекс подстрок длины {k_min} для числа π...")
    pi_index = build_k_index(PI_digits, k=k_min)
    print(f"Индекс построен. Ключей: {len(pi_index)}")

    # 5.5) Кодирование десятичной строки путем поиска совпадений в π
    print("Кодируем поток данных в позиции числа π...")
    blocks = greedy_encode(PI_digits, dec_stream, k_min=k_min, k_try_max=64, prebuilt_index=pi_index)
    print(f"Кодирование завершено. Получено блоков: {len(blocks)}")

    # 5.6) Выделяем fallback-цифры (те, что не удалось закодировать совпадением в π)
    fallback_digits = []
    pos = 0
    for start, length in blocks:
        if start >= 0:
            pos += length
        else:
            # берём соответствующую цифру из исходного потока dec_stream
            fallback_digits.append(dec_stream[pos])
            pos += 1
    fallback_digits = "".join(fallback_digits)
    print(f"Всего fallback-цифр (не найдены в π по {k_min}-граммному критерию): {len(fallback_digits)}")

    # 5.7) Проверка декодирования (для подтверждения корректности кодирования)
    print("Проверяем корректность декодирования...")
    recovered_dec = decode_from_blocks(PI_digits, blocks, original_len=len(dec_stream), fallback_digits=fallback_digits)
    if recovered_dec == dec_stream:
        print("Поток успешно восстановлен из позиций π! ✅")
    else:
        print("Ошибка: восстановленный поток не совпадает с исходным. ❌")
