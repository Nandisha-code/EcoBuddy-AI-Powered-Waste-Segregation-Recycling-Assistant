import gradio as gr
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# 1) Knowledge Base (RAG Docs)
# -----------------------------
knowledge_base = [
    {
        "title": "Wet Waste",
        "content": """Wet waste includes food scraps, vegetable peels, fruit waste, tea bags, coffee grounds, egg shells.
Disposal: Put in green bin. Compost if possible.
Why important: Wet waste can be composted and reduced landfill load."""
    },
    {
        "title": "Dry Waste",
        "content": """Dry waste includes paper, cardboard, plastic, metal, glass, tetra packs, wrappers.
Disposal: Put in blue bin. Keep it clean and dry.
Why important: Dry waste can be recycled and reused."""
    },
    {
        "title": "E-Waste",
        "content": """E-waste includes mobile phones, chargers, earphones, laptops, batteries, electronic boards.
Disposal: Submit to authorized e-waste collection centers.
Warning: Do NOT mix with wet or dry waste."""
    },
    {
        "title": "Hazardous Waste",
        "content": """Hazardous waste includes used masks, sanitary pads, expired medicines, chemicals, paint cans, sharp glass pieces.
Disposal: Wrap safely and give separately.
Warning: Can cause infections and injuries if mixed."""
    },
    {
        "title": "Plastic Waste",
        "content": """Plastic waste includes bottles, covers, bags, packaging.
Disposal: Keep it dry. Prefer reusable alternatives.
Tip: Avoid single-use plastic to support sustainability."""
    },
    {
        "title": "Composting Guide",
        "content": """Composting converts wet waste into natural fertilizer.
Steps: collect wet waste -> place in compost bin -> add dry leaves -> mix regularly.
Benefit: reduces methane emissions and improves soil health."""
    },
]

kb_df = pd.DataFrame(knowledge_base)

# Build TF-IDF Retriever (RAG Retrieval Part)
vectorizer = TfidfVectorizer(stop_words="english")
kb_vectors = vectorizer.fit_transform(kb_df["content"])

def retrieve_docs(query, top_k=2):
    query_vec = vectorizer.transform([query])
    sims = cosine_similarity(query_vec, kb_vectors).flatten()
    top_indices = sims.argsort()[::-1][:top_k]
    results = []
    for idx in top_indices:
        results.append((kb_df.iloc[idx]["title"], kb_df.iloc[idx]["content"], sims[idx]))
    return results


# -----------------------------
# 2) AI Waste Classification
# -----------------------------
waste_rules = {
    "wet waste": ["banana peel", "vegetable peel", "food", "leftover", "tea", "coffee", "egg", "fruit", "chapati", "rice"],
    "dry waste": ["paper", "cardboard", "book", "plastic bottle", "metal", "tin", "glass bottle", "wrapper", "tetra pack"],
    "e-waste": ["mobile", "phone", "charger", "earphone", "laptop", "keyboard", "mouse", "battery", "circuit", "electronics"],
    "hazardous waste": ["medicine", "expired medicine", "mask", "sanitary", "diaper", "chemical", "paint", "blade", "broken glass"],
}

def classify_waste(item_name):
    item_name = item_name.lower().strip()

    for category, keywords in waste_rules.items():
        for kw in keywords:
            if kw in item_name:
                return category

    # fallback guess
    if "plastic" in item_name:
        return "dry waste"
    if "glass" in item_name:
        return "dry waste"
    if "food" in item_name:
        return "wet waste"

    return "dry waste"


# -----------------------------
# 3) Main EcoBuddy Function
# -----------------------------
def ecobuddy(item, city="India"):
    if not item or len(item.strip()) == 0:
        return "❌ Please enter an item name.", "", ""

    category = classify_waste(item)

    # RAG Retrieval
    docs = retrieve_docs(item, top_k=2)

    response = f"""✅ **EcoBuddy Result**
📌 **Item:** {item}
🗑️ **Predicted Category:** **{category.upper()}**

### ✅ What you should do:
"""

    if category == "wet waste":
        response += "- Put in **Green Bin**\n- Best option: **Compost it** 🌱\n"
    elif category == "dry waste":
        response += "- Put in **Blue Bin**\n- Keep it **dry & clean**\n- Send for recycling ♻️\n"
    elif category == "e-waste":
        response += "- Do **NOT** throw in bins ❌\n- Give to **authorized e-waste center**\n"
    else:
        response += "- Wrap separately and dispose safely ⚠️\n- Avoid mixing with other waste\n"

    response += "\n🌍 **Sustainability Tip:** Reduce waste, reuse items, and avoid single-use plastics.\n"

    retrieved_text = ""
    for i, (title, content, score) in enumerate(docs, 1):
        retrieved_text += f"\n\n---\n### 🔎 Retrieved Doc {i}: {title} (score: {score:.2f})\n{content}\n"

    sdg_map = """✅ SDG Mapping:
- SDG 11: Sustainable Cities and Communities
- SDG 12: Responsible Consumption and Production
- SDG 13: Climate Action (optional)

✅ AI Elements Used:
- Waste classification (AI logic)
- Retrieval-based grounding (TF-IDF similarity search) - RAG style
- Explainable output and safe disposal warnings
"""

    return response, retrieved_text, sdg_map


# -----------------------------
# 4) Gradio UI
# -----------------------------
demo = gr.Interface(
    fn=ecobuddy,
    inputs=[
        gr.Textbox(label="Enter waste item (example: battery, banana peel, plastic bottle)", placeholder="Type here..."),
        gr.Textbox(label="Location (optional)", value="India")
    ],
    outputs=[
        gr.Markdown(label="EcoBuddy Answer"),
        gr.Markdown(label="RAG Retrieval (Knowledge Base Results)"),
        gr.Markdown(label="SDG + AI Summary"),
    ],
    title="EcoBuddy: AI Waste Segregation Assistant (RAG + Sustainability)",
    description="EcoBuddy helps users segregate waste correctly using AI + RAG-style retrieval from a knowledge base."
)

if __name__ == "__main__":
    demo.launch()
