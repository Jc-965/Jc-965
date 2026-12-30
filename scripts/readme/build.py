"""Build the images that the profile README displays.

Run this after editing ``content.py`` or any drawing::

    python scripts/readme/build.py

The contribution section is separate because the workflow refreshes it on a schedule::

    python scripts/readme/build.py year --contributions contributions.json --output dist
"""

import argparse
import textwrap
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import content
import hero
import stack
import year
from ascii_art import LOOP, THEMES, arrow, icon, label, rule, write_svg
from campus import campus
from figures import arm_raise, terrier
from lettering import button, button_width, project_name, title

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "readme"


def build_hero(pool, output):
    count = hero.FRAMES + hero.INTRO
    for theme in THEMES:
        frames = pool.map(hero.draw, [(frame, theme) for frame in range(count)])
        loop, intro = frames[: hero.FRAMES], frames[hero.FRAMES :]
        text = f"{' '.join(content.NAME).title()}. {' '.join(content.TAGLINE)}"
        path = output / f"hero-{theme}.svg"
        write_svg(path, theme, hero.SIZE, text, loop, intro, hero.tagline())


def build_now(output):
    # Three columns: dates, organization with job title, and a two-line highlight beside them.
    middle, right = 250, 504
    static = [label(middle, 56, content.ROLE, 16, "ink")]
    for i, line in enumerate(textwrap.wrap(content.ROLE_DESCRIPTION, 71)):
        static.append(label(middle, 84 + i * 21, line))
    for i, (dates, organization, job, highlight) in enumerate(content.EXPERIENCE):
        y = 168 + i * 62
        static.append(label(38, y, dates, 12.5, "date"))
        static.append(label(middle, y, organization, 13, "ink"))
        static.append(label(middle, y + 20, job, 12, "dim"))
        for j, line in enumerate(textwrap.wrap(highlight, 42, break_on_hyphens=False)):
            static.append(label(right, y + j * 20, line, 12))
    frames = [title("NOW", frame, y=42) for frame in range(LOOP)]
    past = " ".join(f"{name}, {job}: {text}" for _, name, job, text in content.EXPERIENCE)
    text = f"{content.ROLE}. {content.ROLE_DESCRIPTION} {past}"
    for theme in THEMES:
        path = output / f"now-{theme}.svg"
        write_svg(path, theme, (846, 356), text, frames, static="".join(static))


def draw_card(job):
    """Draw one frame of a project card."""
    index, frame, theme = job
    key, name, _, _ = content.PROJECTS[index]
    figures = {"bark": terrier, "parkiwell": arm_raise}
    figure = campus(frame) if key == "cmumaps" else figures[key](frame, theme)
    return figure + project_name(name, frame / LOOP + index * 0.12, x=18, y=236)


def build_projects(pool, output):
    frames = [title("SELECTED PROJECTS", frame, y=40) for frame in range(LOOP)]
    line = rule("M38 1H808", 0.22)
    for theme in THEMES:
        path = output / f"projects-{theme}.svg"
        write_svg(path, theme, (846, 108), "Selected projects", frames, static=line)

    # The cards share one height, which leaves room for the longest description.
    wrapped = [textwrap.wrap(p[2], 39, break_on_hyphens=False) for p in content.PROJECTS]
    height = 320 + 17 * max(map(len, wrapped))
    for index, (key, name, description, highlight) in enumerate(content.PROJECTS):
        # The outline is open at the bottom, where build_card_links() continues it.
        static = [rule(f"M6.5 {height}V.5h269V{height}", 0.28)]
        for i, line in enumerate(wrapped[index]):
            static.append(label(18, 288 + i * 17, line, 10.5))
        static.append(label(18, height - 20, highlight, 11.5, "accent"))
        static.append(arrow(256, height - 20))
        if key == "cmumaps":
            static.append(label(266, 219, "© OpenStreetMap", 7, "muted", "end"))
        text = f"{name}. {description} {highlight}."
        for theme in THEMES:
            jobs = [(index, frame, theme) for frame in range(LOOP)]
            path = output / f"{key}-{theme}.svg"
            write_svg(
                path, theme, (282, height), text, pool.map(draw_card, jobs), static="".join(static)
            )


def build_card_links(output):
    """Build the two link images that form the bottom of every project card.

    A README image can only have one link, so the card, its portfolio link, and its GitHub link
    are three images that share an outline. Each link image is half as wide as a card.

    The space below the outline separates the cards from the next section. It also keeps the row
    at least as tall as a line of text on phones, where a shorter row would leave a gap.
    """
    width, height, bottom = 141, 66, 35.5
    outlines = {
        "portfolio": f"M6.5 0V{bottom}H{width}M6.5 .5H{width}",
        "github": f"M0 {bottom}H134.5V0M0 .5H134.5M.5 .5V{bottom}",
    }
    for (name, text, x), theme in product(
        (("portfolio", "Portfolio", 30), ("github", "GitHub", 34)), THEMES
    ):
        static = rule(outlines[name], 0.28) + icon(name, x, 11.5) + label(x + 20, 22, text, 11)
        write_svg(output / f"card-{name}-{theme}.svg", theme, (width, height), text, static=static)


def build_stack(output):
    frames = [stack.highlight(frame) for frame in range(LOOP)]
    static = rule("M38 1H808", 0.22) + stack.still()
    groups = (f"{name}: {', '.join(text for _, text in items)}" for name, items in content.STACK)
    text = f"Stack. {'. '.join(groups)}."
    for theme in THEMES:
        write_svg(output / f"stack-{theme}.svg", theme, (846, 311), text, frames, static=static)


def build_links(output):
    """Build one image per link, wide enough that the three fill a row with equal gaps.

    README.md sets each image's width as its share of the 846 pixel row, so update the
    percentages there if the printed ones change.
    """
    margin, row = 38, 846
    widths = [button_width(name) for name in content.LINKS]
    gap = (row - 2 * margin - sum(widths)) / (len(widths) - 1)
    for index, (name, width) in enumerate(zip(content.LINKS, widths, strict=True)):
        before = margin if index == 0 else gap / 2
        after = margin if index == len(widths) - 1 else gap / 2
        size = round(before + width + after, 2), 84
        frames = [button(name, frame, index * 0.12, before, y=30) for frame in range(LOOP)]
        for theme in THEMES:
            write_svg(output / f"{name}-{theme}.svg", theme, size, name, frames)
        print(f"{name}: width {size[0] / row:.2%}")


def main():
    parser = argparse.ArgumentParser(description="Build the profile README images.")
    parser.add_argument("target", nargs="?", choices=("static", "year"), default="static")
    parser.add_argument("--contributions", type=Path, help="GraphQL response for the year target")
    parser.add_argument("--output", type=Path, default=ASSETS)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    if arguments.target == "year":
        if not arguments.contributions:
            parser.error("the year target requires --contributions")
        year.build(arguments.contributions, arguments.output, THEMES)
        return
    with Pool() as pool:
        build_hero(pool, arguments.output)
        build_projects(pool, arguments.output)
    build_now(arguments.output)
    build_card_links(arguments.output)
    build_stack(arguments.output)
    build_links(arguments.output)


if __name__ == "__main__":
    main()
