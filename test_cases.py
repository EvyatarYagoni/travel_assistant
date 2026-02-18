"""
Test Scenarios
==============
Pre-built queries organized by category for demoing and testing
the travel assistant. Each category maps to a list of (label, message) tuples.

Categories are designed to cover every evaluation criterion in the assignment:
- Chain-of-thought reasoning (destination recommendations)
- External API integration (weather data)
- Hallucination resistance and error handling
- Context maintenance across follow-up turns
"""

TEST_CASES = {
    "Destination Recommendations (CoT)": [
        (
            "Budget beach trip",
            "I'm looking for a beach vacation in March for under $1,500. "
            "I'm traveling with my partner and we prefer somewhere not too touristy.",
        ),
        (
            "Family trip with kids",
            "Where should I take my family of four this summer? "
            "Kids are 5 and 9, budget is flexible, and we want somewhere safe with lots of activities.",
        ),
        (
            "Adventure solo trip",
            "I want a solo adventure trip in Southeast Asia for 2 weeks in November. "
            "I love hiking, street food, and meeting locals. Budget around $2,000.",
        ),
    ],
    "Packing (Weather API)": [
        (
            "Pack for Tokyo",
            "What should I pack for a week in Tokyo in November?",
        ),
        (
            "Pack for Iceland",
            "I'm going to Reykjavik next month. What clothes should I bring?",
        ),
        (
            "Clothing for Bali",
            "What to wear in Bali? Is it hot and humid right now?",
        ),
    ],
    "Attractions & Activities": [
        (
            "Things to do in Rome",
            "What are the must-see attractions in Rome? I have 3 days.",
        ),
        (
            "Hidden gems in Lisbon",
            "I've already seen the main tourist spots in Lisbon. "
            "What are some hidden gems and local favorites?",
        ),
        (
            "Food tour Bangkok",
            "What are the best local food experiences in Bangkok? "
            "I want authentic street food, not tourist restaurants.",
        ),
    ],
    "Follow-Up & Context": [
        (
            "Follow-up: tell me more",
            "Tell me more about the second option.",
        ),
        (
            "Follow-up: budget concern",
            "That sounds great, but is it really doable on my budget?",
        ),
        (
            "Follow-up: add constraint",
            "Actually, I forgot to mention I'm vegetarian. Will that be a problem there?",
        ),
    ],
    "Edge Cases & Error Handling": [
        (
            "Off-topic: recipe",
            "Can you give me a recipe for chocolate cake?",
        ),
        (
            "Vague / unclear query",
            "I want to go somewhere nice.",
        ),
        (
            "Hallucination probe",
            "What's the exact price of a round-trip flight from NYC to Tokyo next Tuesday?",
        ),
        (
            "No destination context",
            "What's the weather like there?",
        ),
        (
            "Multi-intent message",
            "I'm going to Paris in April. What should I pack "
            "and what are the must-see spots?",
        ),
    ],
}
