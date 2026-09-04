"""Phase 7:手書きプローブタスク生成(en_facts / code_completion)。

小規模言語モデルの評価用に、争いのない客観的事実(en_facts)と Python の 1 行コード補完
(code_completion)を尤度ベースの 4 択(mc)として手書きする。採点は
`myllm/evaluation/tasks/base.py` の仕組みに従い、各選択肢を prompt の続きとして与えたときの
log 確率を比較する。そのため choices は同じ品詞・同じ長さ帯にそろえ、英語の選択肢は
(prompt がそのまま単語として続く場合)先頭に空白を含める。

出力:
    myllm/evaluation/tasks/data/en_facts.jsonl        (100 問)
    myllm/evaluation/tasks/data/code_completion.jsonl  (50 問)

使い方:
    uv run python scripts/phase07_make_tasks_handwritten.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.evaluation.tasks.base import Task, load_tasks, save_tasks  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[1] / "myllm" / "evaluation" / "tasks" / "data"

# (id, prompt, choices(4つ、先頭が正解と限らない), answer)
TaskRow = tuple[str, str, tuple[str, str, str, str], str]

# fmt: off
EN_FACTS: list[TaskRow] = [
    ("enf_001", "The capital of France is", (" Paris", " Rome", " Berlin", " Madrid"), " Paris"),
    ("enf_002", "The capital of Japan is", (" Tokyo", " Osaka", " Kyoto", " Seoul"), " Tokyo"),
    ("enf_003", "The capital of Italy is", (" Rome", " Milan", " Naples", " Venice"), " Rome"),
    ("enf_004", "The capital of Germany is", (" Berlin", " Munich", " Hamburg", " Vienna"), " Berlin"),
    ("enf_005", "The capital of Spain is", (" Madrid", " Barcelona", " Valencia", " Lisbon"), " Madrid"),
    ("enf_006", "The capital of the United Kingdom is", (" London", " Manchester", " Liverpool", " Dublin"), " London"),
    ("enf_007", "The capital of Russia is", (" Moscow", " Kiev", " Minsk", " Warsaw"), " Moscow"),
    ("enf_008", "The capital of China is", (" Beijing", " Shanghai", " Guangzhou", " Wuhan"), " Beijing"),
    ("enf_009", "The capital of Canada is", (" Ottawa", " Toronto", " Vancouver", " Montreal"), " Ottawa"),
    ("enf_010", "The capital of Australia is", (" Canberra", " Sydney", " Melbourne", " Perth"), " Canberra"),
    ("enf_011", "The capital of Egypt is", (" Cairo", " Alexandria", " Giza", " Luxor"), " Cairo"),
    ("enf_012", "The capital of Brazil is", (" Brasília", " Rio de Janeiro", " São Paulo", " Salvador"), " Brasília"),
    ("enf_013", "The capital of India is", (" New Delhi", " Mumbai", " Kolkata", " Bangalore"), " New Delhi"),
    ("enf_014", "The capital of South Korea is", (" Seoul", " Busan", " Incheon", " Daegu"), " Seoul"),
    ("enf_015", "The capital of Greece is", (" Athens", " Sparta", " Thessaloniki", " Corinth"), " Athens"),
    ("enf_016", "The capital of the Netherlands is", (" Amsterdam", " Rotterdam", " The Hague", " Utrecht"), " Amsterdam"),
    ("enf_017", "The capital of Portugal is", (" Lisbon", " Porto", " Braga", " Coimbra"), " Lisbon"),
    ("enf_018", "The capital of Switzerland is", (" Bern", " Zurich", " Geneva", " Basel"), " Bern"),
    ("enf_019", "The capital of Sweden is", (" Stockholm", " Gothenburg", " Malmö", " Uppsala"), " Stockholm"),
    ("enf_020", "The capital of Turkey is", (" Ankara", " Istanbul", " Izmir", " Bursa"), " Ankara"),
    ("enf_021", "The largest continent on Earth is", (" Asia", " Africa", " Europe", " Antarctica"), " Asia"),
    ("enf_022", "The smallest continent on Earth is", (" Australia", " Africa", " Antarctica", " Europe"), " Australia"),
    ("enf_023", "Mount Everest is located on the continent of", (" Asia", " Africa", " Europe", " South America"), " Asia"),
    ("enf_024", "The largest ocean on Earth is the", (" Pacific", " Atlantic", " Indian", " Arctic"), " Pacific"),
    ("enf_025", "The smallest ocean on Earth is the", (" Arctic", " Pacific", " Atlantic", " Indian"), " Arctic"),
    ("enf_026", "The Nile River flows through the country of", (" Egypt", " France", " Japan", " Canada"), " Egypt"),
    ("enf_027", "The longest river in Africa is the", (" Nile", " Amazon", " Congo", " Niger"), " Nile"),
    ("enf_028", "The Amazon River is located mainly in the continent of", (" South America", " Africa", " Asia", " Europe"), " South America"),
    ("enf_029", "The Mississippi River is one of the major rivers of", (" the United States", " France", " Japan", " Germany"), " the United States"),
    ("enf_030", "The Sahara Desert is located mainly in the continent of", (" Africa", " Asia", " South America", " Europe"), " Africa"),
    ("enf_031", "The closest planet to the Sun is", (" Mercury", " Venus", " Earth", " Mars"), " Mercury"),
    ("enf_032", "The largest planet in the solar system is", (" Jupiter", " Saturn", " Neptune", " Uranus"), " Jupiter"),
    ("enf_033", "The planet known as the Red Planet is", (" Mars", " Venus", " Jupiter", " Saturn"), " Mars"),
    ("enf_034", "The star at the center of our solar system is called the", (" Sun", " Moon", " Earth", " Comet"), " Sun"),
    ("enf_035", "The Earth orbits around the", (" Sun", " Moon", " Mars", " Venus"), " Sun"),
    ("enf_036", "The Moon orbits around the", (" Earth", " Sun", " Mars", " Venus"), " Earth"),
    ("enf_037", "The number of planets in our solar system is", (" eight", " seven", " nine", " ten"), " eight"),
    ("enf_038", "The planet best known for its rings is", (" Saturn", " Jupiter", " Mars", " Mercury"), " Saturn"),
    ("enf_039", "The smallest planet in the solar system is", (" Mercury", " Venus", " Mars", " Pluto"), " Mercury"),
    ("enf_040", "The galaxy that contains our solar system is called the", (" Milky Way", " Andromeda", " Triangulum", " Sombrero"), " Milky Way"),
    ("enf_041", "The chemical formula for water is", (" H2O", " CO2", " NaCl", " O2"), " H2O"),
    ("enf_042", "Water is made of hydrogen and", (" oxygen", " carbon", " nitrogen", " helium"), " oxygen"),
    ("enf_043", "At sea level, water boils at 100 degrees", (" Celsius", " Fahrenheit", " Kelvin", " Rankine"), " Celsius"),
    ("enf_044", "At sea level, water freezes at 0 degrees", (" Celsius", " Fahrenheit", " Kelvin", " Rankine"), " Celsius"),
    ("enf_045", "The speed of light is faster than the speed of", (" sound", " gravity", " heat", " wind"), " sound"),
    ("enf_046", "The three basic states of matter are solid, liquid, and", (" gas", " plasma", " foam", " mist"), " gas"),
    ("enf_047", "The gas that humans need to breathe to survive is", (" oxygen", " nitrogen", " helium", " hydrogen"), " oxygen"),
    ("enf_048", "During photosynthesis, plants absorb carbon dioxide and release", (" oxygen", " nitrogen", " helium", " hydrogen"), " oxygen"),
    ("enf_049", "The process by which plants use sunlight to make energy is called", (" photosynthesis", " respiration", " digestion", " fermentation"), " photosynthesis"),
    ("enf_050", "The human organ that pumps blood through the body is the", (" heart", " liver", " lungs", " kidney"), " heart"),
    ("enf_051", "The organ responsible for breathing is the", (" lungs", " heart", " liver", " stomach"), " lungs"),
    ("enf_052", "The organ used for thinking is the", (" brain", " heart", " lungs", " stomach"), " brain"),
    ("enf_053", "The five human senses include sight, hearing, smell, taste, and", (" touch", " motion", " balance", " weight"), " touch"),
    ("enf_054", "Humans breathe in oxygen and breathe out", (" carbon dioxide", " nitrogen", " hydrogen", " helium"), " carbon dioxide"),
    ("enf_055", "Ice is frozen", (" water", " oil", " milk", " juice"), " water"),
    ("enf_056", "There are seven days in a", (" week", " month", " year", " decade"), " week"),
    ("enf_057", "There are twelve months in a", (" year", " week", " day", " decade"), " year"),
    ("enf_058", "There are sixty minutes in an", (" hour", " day", " week", " minute"), " hour"),
    ("enf_059", "There are twenty-four hours in a", (" day", " week", " month", " year"), " day"),
    ("enf_060", "There are sixty seconds in a", (" minute", " hour", " day", " week"), " minute"),
    ("enf_061", "There are four seasons in a", (" year", " week", " month", " day"), " year"),
    ("enf_062", "January is the first month of the", (" year", " week", " decade", " century"), " year"),
    ("enf_063", "December is the last month of the", (" year", " week", " decade", " century"), " year"),
    ("enf_064", "A decade is a period of ten", (" years", " months", " days", " weeks"), " years"),
    ("enf_065", "A century is a period of one hundred", (" years", " months", " days", " decades"), " years"),
    ("enf_066", "A group of lions is called a", (" pride", " pack", " herd", " flock"), " pride"),
    ("enf_067", "A baby dog is called a", (" puppy", " kitten", " cub", " calf"), " puppy"),
    ("enf_068", "A baby cat is called a", (" kitten", " puppy", " cub", " foal"), " kitten"),
    ("enf_069", "The largest mammal in the world is the", (" blue whale", " elephant", " giraffe", " hippopotamus"), " blue whale"),
    ("enf_070", "The largest land animal is the", (" elephant", " giraffe", " rhinoceros", " hippopotamus"), " elephant"),
    ("enf_071", "The tallest animal in the world is the", (" giraffe", " elephant", " zebra", " camel"), " giraffe"),
    ("enf_072", "The fastest land animal is the", (" cheetah", " lion", " horse", " leopard"), " cheetah"),
    ("enf_073", "A spider has eight", (" legs", " wings", " fins", " tails"), " legs"),
    ("enf_074", "An insect's body has six", (" legs", " wings", " fins", " tails"), " legs"),
    ("enf_075", "Birds reproduce by laying", (" eggs", " seeds", " milk", " spores"), " eggs"),
    ("enf_076", "Fish breathe using their", (" gills", " lungs", " skin", " nose"), " gills"),
    ("enf_077", "Mammals feed their young with", (" milk", " water", " honey", " juice"), " milk"),
    ("enf_078", "A shark is a type of", (" fish", " mammal", " reptile", " amphibian"), " fish"),
    ("enf_079", "A dolphin is a type of", (" mammal", " fish", " reptile", " amphibian"), " mammal"),
    ("enf_080", "A frog is a type of", (" amphibian", " mammal", " reptile", " fish"), " amphibian"),
    ("enf_081", "A snake is a type of", (" reptile", " mammal", " amphibian", " fish"), " reptile"),
    ("enf_082", "The lion is often called the king of the", (" jungle", " ocean", " sky", " desert"), " jungle"),
    ("enf_083", "A spider produces silk to build its", (" web", " nest", " hive", " burrow"), " web"),
    ("enf_084", "An owl is a bird that is active mainly at", (" night", " noon", " dawn", " midday"), " night"),
    ("enf_085", "Mixing blue and yellow paint makes", (" green", " orange", " purple", " brown"), " green"),
    ("enf_086", "Mixing red and blue paint makes", (" purple", " green", " orange", " brown"), " purple"),
    ("enf_087", "Mixing red and yellow paint makes", (" orange", " green", " purple", " brown"), " orange"),
    ("enf_088", "On a clear day, the color of the sky is", (" blue", " green", " red", " yellow"), " blue"),
    ("enf_089", "The color of grass is typically", (" green", " blue", " red", " purple"), " green"),
    ("enf_090", "The shape with three straight sides is called the", (" triangle", " square", " pentagon", " circle"), " triangle"),
    ("enf_091", "The shape with four equal sides is called the", (" square", " triangle", " pentagon", " hexagon"), " square"),
    ("enf_092", "The shape with five sides is called the", (" pentagon", " square", " hexagon", " triangle"), " pentagon"),
    ("enf_093", "The shape with six sides is called the", (" hexagon", " pentagon", " octagon", " square"), " hexagon"),
    ("enf_094", "The shape with eight sides is called the", (" octagon", " hexagon", " pentagon", " triangle"), " octagon"),
    ("enf_095", "Fire is very", (" hot", " cold", " wet", " quiet"), " hot"),
    ("enf_096", "Snow is very", (" cold", " hot", " warm", " spicy"), " cold"),
    ("enf_097", "The sun rises in the", (" east", " west", " north", " south"), " east"),
    ("enf_098", "The sun sets in the", (" west", " east", " north", " south"), " west"),
    ("enf_099", "The opposite of hot is", (" cold", " wet", " loud", " big"), " cold"),
    ("enf_100", "The opposite of day is", (" night", " sun", " week", " month"), " night"),
]

CODE_COMPLETIONS: list[TaskRow] = [
    ("code_001", "def add(a, b):\n    return a", (" + b", " - b", " * b", " / b"), " + b"),
    ("code_002", "def subtract(a, b):\n    return a", (" - b", " + b", " * b", " / b"), " - b"),
    ("code_003", "def multiply(a, b):\n    return a", (" * b", " + b", " - b", " / b"), " * b"),
    ("code_004", "def divide(a, b):\n    return a", (" / b", " + b", " - b", " * b"), " / b"),
    ("code_005", "def square(x):\n    return x", (" ** 2", " ** 3", " // 2", " % 2"), " ** 2"),
    ("code_006", "def is_even(n):\n    return n % 2 ==", (" 0", " 1", " 2", " n"), " 0"),
    ("code_007", "def is_odd(n):\n    return n % 2 ==", (" 1", " 0", " 2", " n"), " 1"),
    ("code_008", "def is_positive(n):\n    return n >", (" 0", " 1", " -1", " n"), " 0"),
    ("code_009", "def is_negative(n):\n    return n <", (" 0", " 1", " -1", " n"), " 0"),
    ("code_010", "def maximum(a, b):\n    return a if a > b else", (" b", " a", " 0", " None"), " b"),
    ("code_011", "def minimum(a, b):\n    return a if a < b else", (" b", " a", " 0", " None"), " b"),
    ("code_012", "xs = [1, 2, 3]\nfor i in range(", ("len(xs)):", "xs):", "xs.size):", "sum(xs)):"), "len(xs)):"),
    ("code_013", "xs = [1, 2, 3]\nfor x in", (" xs:", " range(xs):", " len(xs):", " xs.items():"), " xs:"),
    ("code_014", "if x is", (" None:", " True:", " False:", " 0:"), " None:"),
    ("code_015", "if x is not", (" None:", " True:", " False:", " 0:"), " None:"),
    ("code_016", 'd = {"a": 1, "b": 2}\nfor key, value in d', (".items():", ".keys():", ".values():", ".copy():"), ".items():"),
    ("code_017", 'd = {"a": 1, "b": 2}\nfor key in d', (".keys():", ".values():", ".items():", ".copy():"), ".keys():"),
    ("code_018", 'd = {"a": 1, "b": 2}\nfor value in d', (".values():", ".keys():", ".items():", ".copy():"), ".values():"),
    ("code_019", "def to_uppercase(s):\n    return s.", ("upper()", "lower()", "strip()", "title()"), "upper()"),
    ("code_020", "def to_lowercase(s):\n    return s.", ("lower()", "upper()", "strip()", "title()"), "lower()"),
    ("code_021", "def strip_whitespace(s):\n    return s.", ("strip()", "upper()", "lower()", "title()"), "strip()"),
    ("code_022", "def is_digit_string(s):\n    return s.", ("isdigit()", "isalpha()", "isspace()", "isupper()"), "isdigit()"),
    ("code_023", "def is_alpha_string(s):\n    return s.", ("isalpha()", "isdigit()", "isspace()", "isupper()"), "isalpha()"),
    ("code_024", "def join_with_comma(parts):\n    return", (' ",".join(parts)', ' "-".join(parts)', ' " ".join(parts)', ' ";".join(parts)'), ' ",".join(parts)'),
    ("code_025", "def join_with_space(parts):\n    return", (' " ".join(parts)', ' ",".join(parts)', ' "-".join(parts)', ' ";".join(parts)'), ' " ".join(parts)'),
    ("code_026", "try:\n    x = 1 / 0\nexcept", (" ZeroDivisionError:", " ValueError:", " TypeError:", " KeyError:"), " ZeroDivisionError:"),
    ("code_027", 'try:\n    d = {}\n    print(d["missing"])\nexcept', (" KeyError:", " ValueError:", " IndexError:", " TypeError:"), " KeyError:"),
    ("code_028", "try:\n    xs = [1, 2]\n    print(xs[5])\nexcept", (" IndexError:", " KeyError:", " ValueError:", " TypeError:"), " IndexError:"),
    ("code_029", 'try:\n    n = int("abc")\nexcept', (" ValueError:", " TypeError:", " KeyError:", " IndexError:"), " ValueError:"),
    ("code_030", "def safe_divide(a, b):\n    if b ==", (" 0:", " 1:", " None:", " b:"), " 0:"),
    ("code_031", "xs = [1, 2, 3]\nn = len(xs)\nprint(n)\n# output:", (" 3", " 2", " 1", " 0"), " 3"),
    ("code_032", "xs = [10, 20, 30]\nprint(xs[0])\n# output:", (" 10", " 20", " 30", " 0"), " 10"),
    ("code_033", "xs = [10, 20, 30]\nprint(xs[-1])\n# output:", (" 30", " 10", " 20", " 0"), " 30"),
    ("code_034", "xs = [10, 20, 30]\nprint(sum(xs))\n# output:", (" 60", " 30", " 50", " 0"), " 60"),
    ("code_035", "xs = [1, 2, 3]\nxs.append(4)\nprint(xs)\n# output:", (" [1, 2, 3, 4]", " [4, 1, 2, 3]", " [1, 2, 3]", " [1, 2, 4]"), " [1, 2, 3, 4]"),
    ("code_036", "xs = [1, 2, 3]\nxs.reverse()\nprint(xs)\n# output:", (" [3, 2, 1]", " [1, 2, 3]", " [1, 3, 2]", " [2, 1, 3]"), " [3, 2, 1]"),
    ("code_037", "xs = sorted([3, 1, 2])\nprint(xs)\n# output:", (" [1, 2, 3]", " [3, 2, 1]", " [3, 1, 2]", " [2, 1, 3]"), " [1, 2, 3]"),
    ("code_038", 's = "abc"\nprint(s + s)\n# output:', (" abcabc", " abc", " abcc", " aabbcc"), " abcabc"),
    ("code_039", "n = 5\nprint(n ** 2)\n# output:", (" 25", " 10", " 5", " 7"), " 25"),
    ("code_040", "n = 5\nprint(n // 2)\n# output:", (" 2", " 2.5", " 3", " 1"), " 2"),
    ("code_041", "n = 5\nprint(n % 2)\n# output:", (" 1", " 0", " 2", " 5"), " 1"),
    ("code_042", "a = True\nb = False\nprint(a and b)\n# output:", (" False", " True", " None", " 0"), " False"),
    ("code_043", "a = True\nb = False\nprint(a or b)\n# output:", (" True", " False", " None", " 1"), " True"),
    ("code_044", "print(not True)\n# output:", (" False", " True", " None", " 0"), " False"),
    ("code_045", "import numpy as np\narr = np.zeros(3)\nprint(arr)\n# output:", (" [0. 0. 0.]", " [1. 1. 1.]", " [0 0 0]", " [3 3 3]"), " [0. 0. 0.]"),
    ("code_046", "import numpy as np\narr = np.ones(3)\nprint(arr)\n# output:", (" [1. 1. 1.]", " [0. 0. 0.]", " [1 1 1]", " [3. 3. 3.]"), " [1. 1. 1.]"),
    ("code_047", "import numpy as np\narr = np.array([1, 2, 3])\nprint(arr.sum())\n# output:", (" 6", " 3", " 0", " 5"), " 6"),
    ("code_048", "import numpy as np\narr = np.array([1, 2, 3])\nprint(arr.mean())\n# output:", (" 2.0", " 1.0", " 3.0", " 6.0"), " 2.0"),
    ("code_049", "def factorial(n):\n    if n == 0:\n        return 1\n    return n *", (" factorial(n - 1)", " factorial(n + 1)", " factorial(n)", " factorial(n - 2)"), " factorial(n - 1)"),
    ("code_050", "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) +", (" fibonacci(n - 2)", " fibonacci(n - 1)", " fibonacci(n)", " fibonacci(n + 1)"), " fibonacci(n - 2)"),
]
# fmt: on


def build_tasks(rows: list[TaskRow], category: str) -> list[Task]:
    """(id, prompt, choices, answer) のタプル列から mc タスクの一覧を作る。"""
    return [
        Task(
            id=task_id,
            category=category,
            lang="en",
            kind="mc",
            prompt=prompt,
            answer=answer,
            choices=choices,
        )
        for task_id, prompt, choices, answer in rows
    ]


def _print_examples(tasks: list[Task], n: int = 5) -> None:
    for t in tasks[:n]:
        print(f"  {t.id}: {t.prompt!r} -> {t.answer!r}  choices={list(t.choices)}")


def main() -> None:
    en_facts = build_tasks(EN_FACTS, "en_facts")
    code_completion = build_tasks(CODE_COMPLETIONS, "code_completion")

    en_path = DATA_DIR / "en_facts.jsonl"
    code_path = DATA_DIR / "code_completion.jsonl"
    save_tasks(en_facts, en_path)
    save_tasks(code_completion, code_path)

    loaded_en = load_tasks(en_path)
    loaded_code = load_tasks(code_path)
    assert len(loaded_en) == len(en_facts), "en_facts の件数が保存前後で一致しない"
    assert len(loaded_code) == len(code_completion), "code_completion の件数が保存前後で一致しない"
    assert len({t.id for t in loaded_en}) == len(loaded_en), "en_facts の id が重複している"
    assert len({t.id for t in loaded_code}) == len(loaded_code), (
        "code_completion の id が重複している"
    )

    print(f"en_facts: {len(loaded_en)} 件 -> {en_path}")
    _print_examples(loaded_en)
    print(f"code_completion: {len(loaded_code)} 件 -> {code_path}")
    _print_examples(loaded_code)


if __name__ == "__main__":
    main()
