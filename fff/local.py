from streetlevel import streetview

# Вказуємо ваш Pano ID
pano_id = "BbaNxOP8p1S_jZuqk_0rvA"

try:
    # Запит до внутрішнього сервісу Google без API-ключа
    pano = streetview.find_panorama_by_id(pano_id)

    if pano:
        print(f"  • Pano ID: {pano.id}")
        print(f"  • Координати: {pano.lat}, {pano.lon}")
        print(f"  • Дата зйомки: {pano.date}")
        print(f"  • Країна/Регіон: {pano.country_code}")
        print(f"{pano.elevation} м над рівнем моря")
    else:
        print(f" Панораму з ID {pano_id} не знайдено.")
except Exception as e:
    print(f" Помилка виконання: {e}")
