"""
Generate The-Daily-Dish-FAQ.pdf from the FAQ content below.

Edit the FAQ text here, then run:
    pip install reportlab
    python scripts/build_faq_pdf.py

Rules so the chatbot can parse the PDF (see faq_loader.py):
  * each entry looks like   N. Q: question?   A: answer
  * every section heading starts with "Section:"
  * no "Q:" or "A:" inside a question or an answer

SAMPLE DATA: this FAQ is illustrative and has not been verified by the restaurant. It states only facts that
the booking system (reservation.py CONFIG) or the menu file (menu.csv) state; everything else says "not stated".
Never put an invented address, phone number, policy or kitchen practice here. Add a detail only when the
restaurant has verified it.
Keep the opening hours in sync with CONFIG["windows"] in reservation.py
(tests/test_faq_pdf.py checks this).
"""

from pathlib import Path

from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

OUTPUT = Path(__file__).resolve().parent.parent / "The-Daily-Dish-FAQ.pdf"

# DejaVu Sans is used because it contains the rupee sign (₹).
FONT_CANDIDATES = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/dejavu/DejaVuSans.ttf",
     "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"),
    ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
    ("/Library/Fonts/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf"),
]

TITLE = "The Daily Dish - Frequently Asked Questions"
SUBTITLE = "Illustrative sample data, not verified by the restaurant"

FAQ = [
    ("General Information & Location", [
        ("What are your hours of operation?",
         "Bookings are accepted every day in two windows: lunch from 12:00 PM to 3:30 PM "
         "and dinner from 7:00 PM to 11:00 PM. The last table is seated 30 minutes "
         "before closing. The sample records do not say whether the hours change on a particular day."),
        ("Where are you located?",
         "The sample records do not give a verified street address, so I do not list one. "
         "Please get the address from the restaurant's own official channels before visiting."),
        ("What is your phone number?",
         "The sample records do not give a verified phone number, so I do not list one. "
         "Please get it from the restaurant's own official channels."),
        ("Do you have parking available?",
         "The sample records do not say whether parking, valet parking or street parking is "
         "available, so I cannot confirm any. Please ask the restaurant directly."),
    ]),
    ("Reservations & Seating", [
        ("Do I need a reservation?",
         "The sample records do not say whether walk-ins are accepted. You can book a table "
         "right here in this chat. Please ask the restaurant directly about walk-ins."),
        ("How can I make a reservation?",
         "Just type book a table in this chat, for example Book a table for 4 tomorrow "
         "at 8 pm. Bookings are open up to 60 days in advance. The sample records do not "
         "describe other ways to book."),
        ("What is the largest party size you can accommodate?",
         "A single booking in this chat can seat 1 to 12 guests. For larger groups, "
         "please contact the restaurant directly."),
        ("Do you have outdoor seating?",
         "The sample records do not describe the seating areas, such as indoor or outdoor "
         "seating, and the booking system does not take a seating-area choice. "
         "Please ask the restaurant directly."),
        ("How long will you hold my table?",
         "The sample records do not state how long a table is held after the booking time. "
         "Please contact the restaurant directly if you are running late."),
        ("Do you host birthdays and private events?",
         "The sample records do not say whether the restaurant hosts birthdays, anniversaries "
         "or other private events. Please ask the restaurant directly."),
    ]),
    ("Menu & Dietary Needs", [
        ("What type of cuisine do you offer?",
         "The menu covers North Indian tandoor dishes and curries, Hyderabadi biryani and "
         "coastal dishes from Goa and Kerala."),
        ("What is your most popular dish?",
         "The sample records do not name a most popular dish. The menu includes the Butter "
         "Chicken, the Dal Makhani and the Hyderabadi Chicken Dum Biryani, among many others."),
        ("Do you have vegetarian or vegan options?",
         "Yes. Every dish on the menu is marked vegetarian, vegan or non-vegetarian, and the "
         "menu has many vegetarian and vegan dishes. If you need to avoid dairy or any other "
         "ingredient, please ask restaurant staff before ordering; we cannot promise that a "
         "dish can be changed."),
        ("Is your kitchen pure vegetarian?",
         "The menu includes both vegetarian and non-vegetarian dishes. How the two are kept apart in "
         "the kitchen is not described here, so please ask restaurant staff."),
        ("Can you accommodate Jain diets?",
         "For guests who avoid onion and garlic, the illustrative sample menu lists a Jain "
         "Thali, described as made without onion, garlic or root vegetables, and a Jain "
         "Paneer Lababdar, described as made without onion or garlic. These are sample menu "
         "descriptions and have not been verified by the restaurant. Whether other dishes can "
         "be modified to exclude onion and garlic is not established here. Please confirm "
         "directly with restaurant staff before ordering."),
        ("Do you have gluten-free options?",
         "Many dishes carry a gluten-free mark on our menu, but the mark describes the recipe "
         "as listed, not how the kitchen handles food, so we cannot promise that any dish is "
         "free of gluten or of cross-contact. If you "
         "have celiac disease or a gluten allergy, please speak to restaurant staff before "
         "ordering."),
        ("Can I choose the spice level?",
         "The menu marks every dish as mild, medium or hot. The sample records do not say "
         "whether a dish can be made milder or spicier. Please ask your server when you order."),
        ("Do you have a kids' menu?",
         "Yes, the menu has a Kids section with three dishes, all marked mild: the Kids Mini "
         "Butter Chicken Bowl, the Kids Paneer Kathi Roll and the Kids Cheese Naan."),
        ("Is your menu available online?",
         "The sample records do not say whether the menu is published online. "
         "You can ask this chatbot about dishes by diet, spice level or budget."),
        ("Do you offer takeout or delivery?",
         "The sample records do not say whether takeaway or delivery is offered. "
         "Please ask the restaurant directly."),
        ("Do you serve alcohol?",
         "The menu lists no alcoholic drinks. The Drinks section has lassi, chaas, chai, "
         "fresh lime soda and jaljeera. The sample records do not state a policy on alcohol, "
         "so please ask the restaurant directly."),
        ("What payment methods do you accept?",
         "The sample records do not state which payment methods are accepted. "
         "Please ask the restaurant directly."),
        ("Are the menu prices inclusive of GST?",
         "The menu file lists a price for each dish and does not say whether GST or a "
         "service charge is included or added. Please ask the restaurant directly."),
        ("Do you have Wi-Fi?",
         "The sample records do not say whether Wi-Fi is available. Please ask the restaurant directly."),
        ("Are you wheelchair accessible?",
         "The sample records do not state whether the restaurant is wheelchair accessible, "
         "so I cannot confirm it. Please ask restaurant staff before you visit."),
        ("Do you sell gift vouchers?",
         "The sample records do not say whether gift vouchers are sold. Please ask the restaurant directly."),
    ]),
    ("Specific to The Daily Dish", [
        ("Do you have any daily specials?",
         "The sample records do not list any daily or weekend specials. The menu has three "
         "thalis: the Veg Thali, the Non-Veg Thali and the Jain Thali."),
        ("Do you have a lunch offer?",
         "The sample records do not list any lunch offer. Please ask the restaurant directly."),
        ("Can I bring my own cake for a celebration?",
         "The sample records do not state whether guests may bring their own cake, or whether "
         "a fee applies. Please ask the restaurant directly."),
        ("What is the dress code?",
         "The sample records do not state a dress code."),
        ("Do you take bulk or catering orders?",
         "The sample records do not say whether the restaurant takes bulk or catering orders. "
         "Please ask the restaurant directly."),
    ]),
]


def register_fonts():
    for regular, bold in FONT_CANDIDATES:
        if Path(regular).exists() and Path(bold).exists():
            pdfmetrics.registerFont(TTFont("Body", regular))
            pdfmetrics.registerFont(TTFont("Body-Bold", bold))
            return "Body", "Body-Bold"
    raise SystemExit("No Unicode font found. Install DejaVu Sans or edit FONT_CANDIDATES.")


def build():
    body, bold = register_fonts()
    styles = {
        "title": ParagraphStyle("title", fontName=bold, fontSize=18, leading=24,
                                alignment=TA_CENTER, spaceAfter=4),
        "subtitle": ParagraphStyle("subtitle", fontName=body, fontSize=11,
                                   alignment=TA_CENTER, spaceAfter=16),
        "section": ParagraphStyle("section", fontName=bold, fontSize=13, leading=18,
                                  spaceBefore=14, spaceAfter=6),
        "q": ParagraphStyle("q", fontName=bold, fontSize=10.5, leading=15, spaceBefore=6),
        "a": ParagraphStyle("a", fontName=body, fontSize=10.5, leading=15,
                            leftIndent=14, spaceAfter=4),
    }

    story = [Paragraph(TITLE, styles["title"]),
             Paragraph(SUBTITLE, styles["subtitle"])]
    number = 1
    for heading, entries in FAQ:
        story.append(Paragraph(f"Section: {heading}", styles["section"]))
        for question, answer in entries:
            story.append(Paragraph(f"{number}. Q: {question}", styles["q"]))
            story.append(Paragraph(f"A: {answer}", styles["a"]))
            number += 1
        story.append(Spacer(1, 4))

    SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, title=TITLE,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
    ).build(story)
    print(f"Wrote {OUTPUT} with {number - 1} FAQs")


if __name__ == "__main__":
    build()
