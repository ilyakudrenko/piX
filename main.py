from hub import PiHub

hub = PiHub()  # по умолчанию длина-префикс 12 цифр
hub.attach_pi_file("CORE.txt")
hub.attach_dataset_file("/absolute/path/to/dataset.txt")

digits = hub.dataset_to_digits(assume_text_utf8=True)
print("digits preview:", digits[:120], "...")

hits = hub.search_in_pi(report_limit=5)
print("first positions in π:", hits)
