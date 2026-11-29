import pandas as pd

from shagent.data.masking import build_pattern, mask_terms, mask_text


def test_titles_lose_category_words_but_keep_brand_and_colour():
    pattern = build_pattern(
        mask_terms(["Casual Shoes", "Tshirts", "Perfume and Body Mist", "Watches"], ["t-shirt"])
    )
    titles = pd.Series(
        [
            "Puma Men Black Casual Shoes",
            "Nike Men's Orange T-shirt",
            "Ralph Lauren Men Body Mist and Perfume",
            "Fastrack Men Black Dial Watch",
            "Gas Men Europa White Shoes",
        ]
    )
    assert mask_text(titles, pattern).tolist() == [
        "Puma Men Black",
        "Nike Men's Orange",
        "Ralph Lauren Men Body and Perfume",  # only full names and the head noun "mist"
        "Fastrack Men Black Dial",
        "Gas Men Europa White",
    ]
