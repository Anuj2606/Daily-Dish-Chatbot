"""
Generate The-Daily-Dish-FAQ.pdf from the FAQ content below.

Edit the FAQ text here, then run:
    pip install reportlab
    python scripts/build_faq_pdf.py

Rules so the chatbot can parse the PDF (see faq_loader.py):
  * each entry looks like   N. Q: question?   A: answer
  * every section heading starts with "Section:"
  * no "Q:" or "A:" inside a question or an answer

PLACEHOLDERS: address, phone number and policies are SAMPLE data.
Replace them with the real restaurant's details.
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
SUBTITLE = "Authentic Indian cuisine"

FAQ = [
    ("General Information & Location", [
        ("What are your hours of operation?",
         "The Daily Dish is open every day. Lunch is served from 12:00 PM to 3:30 PM "
         "and dinner from 7:00 PM to 11:00 PM. Our last table is seated 30 minutes "
         "before closing."),
        ("Where are you located?",
         "We are located at 123 Culinary Avenue, Foodie Nagar, Pune, Maharashtra 411001."),
        ("What is your phone number?",
         "You can reach us at +91 20 1234 5678."),
        ("Do you have parking available?",
         "Yes, we offer complimentary valet parking. Street parking is also available nearby."),
    ]),
    ("Reservations & Seating", [
        ("Do I need a reservation?",
         "Walk-ins are welcome, but reservations are highly recommended, especially on "
         "weekends, festival days and for larger family groups. You can book a table "
         "right here in this chat, on our website or by calling us."),
        ("How can I make a reservation?",
         "Just type book a table in this chat, for example Book a table for 4 tomorrow "
         "at 8 pm. You can also call us on +91 20 1234 5678. Bookings are open up to "
         "60 days in advance."),
        ("What is the largest party size you can accommodate?",
         "We can comfortably seat up to 12 guests on a single booking. For larger groups "
         "such as family functions or kitty parties, please contact our events coordinator."),
        ("Do you have outdoor seating?",
         "Yes, we have a lovely garden courtyard, weather permitting. Please request "
         "outdoor seating when making your reservation. Our indoor dining area is "
         "fully air-conditioned."),
        ("How long will you hold my table?",
         "We hold reserved tables for 15 minutes after the booking time. Please call us "
         "if you are running late."),
        ("Do you host birthdays and private events?",
         "Yes, we host birthdays, anniversaries, kitty parties and corporate lunches. "
         "Our events coordinator can help with decor, set menus and custom thalis. "
         "Please book at least 3 days in advance."),
    ]),
    ("Menu & Dietary Needs", [
        ("What type of cuisine do you offer?",
         "The Daily Dish serves authentic Indian cuisine: North Indian tandoor and "
         "curries, Hyderabadi biryani and coastal favourites from Goa and Kerala."),
        ("What is your most popular dish?",
         "Our Butter Chicken with Butter Naan, Dal Makhani and Hyderabadi Chicken Dum "
         "Biryani are consistent guest favourites!"),
        ("Do you have vegetarian or vegan options?",
         "Absolutely! More than half of our menu is vegetarian, and some dishes are marked "
         "vegan. If you need to avoid dairy or any other ingredient, please ask restaurant "
         "staff before ordering; we cannot promise that a dish can be changed."),
        ("Is your kitchen pure vegetarian?",
         "We serve both vegetarian and non-vegetarian food. How the two are kept apart in "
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
         "free of gluten or of cross-contact. Our breads are made with wheat flour. If you "
         "have celiac disease or a gluten allergy, please speak to restaurant staff before "
         "ordering."),
        ("Can I choose the spice level?",
         "Of course! Every dish can be made mild, medium or spicy. Just let your server know."),
        ("Do you have a kids' menu?",
         "Yes, we have a special menu for our younger guests with mild, kid-friendly dishes."),
        ("Is your menu available online?",
         "Yes, you can view our current menu, including prices, on our website. You can "
         "also ask this chatbot to recommend dishes by diet, spice level or budget."),
        ("Do you offer takeout or delivery?",
         "We offer takeaway, and you can place your order by phone. We deliver through "
         "Swiggy and Zomato."),
        ("Do you serve alcohol?",
         "We are a family restaurant and do not serve alcohol. We have a range of "
         "mocktails, lassi, chaas and fresh lime sodas."),
        ("What payment methods do you accept?",
         "We accept UPI (Google Pay, PhonePe, Paytm), credit and debit cards, and cash."),
        ("Are the menu prices inclusive of GST?",
         "Menu prices are exclusive of GST, which is added to the bill at 5 percent. "
         "We do not charge any service charge."),
        ("Do you have Wi-Fi?",
         "Yes, we offer complimentary Wi-Fi for our guests. Please ask your server for "
         "the password."),
        ("Are you wheelchair accessible?",
         "Yes, The Daily Dish is fully wheelchair accessible."),
        ("Do you sell gift vouchers?",
         "Yes, gift vouchers are available at the restaurant and on our website."),
    ]),
    ("Specific to The Daily Dish", [
        ("Do you have any daily specials?",
         "Yes! Our chef prepares a Daily Dish Special thali on weekdays and a regional "
         "specialty on weekends. Please ask your server or check the specials board."),
        ("Do you have a lunch offer?",
         "Yes, our Express Lunch Thali is served Monday to Friday during lunch hours "
         "and reaches your table within 20 minutes."),
        ("Can I bring my own cake for a celebration?",
         "We have a selection of delicious desserts. If you wish to bring your own cake, "
         "a cake-cutting fee of Rs. 500 applies."),
        ("What is the dress code?",
         "We have a smart casual dress code."),
        ("Do you take bulk or catering orders?",
         "Yes, we cater for 20 or more guests. Please place bulk orders at least 48 hours "
         "in advance by calling us."),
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
