# читаем исходные данные (файл лежит рядом со скриптом)
with open("Pi - Dec.txt", "r", encoding="utf-8") as f:
    s = f.read().replace("\n", "").replace("\r", "").strip()

if s.startswith("3"):
    CORE = s
else:
    CORE = "3." + s

# опционально — проверка
print("CORE готова. Пример:", CORE[:20] + "...")
