import json
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Any, List
from datetime import datetime
from dotenv import load_dotenv

from difflib import get_close_matches   # ← added for fuzzy search

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RoomInputOptions,
    WorkerOptions,
    cli,
    function_tool,
    RunContext,
)

from livekit.plugins import silero, deepgram, google, murf, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

# ----------------------------------------------------------
# Logging
# ----------------------------------------------------------
logger = logging.getLogger("quickcart_agent")
logger.setLevel(logging.INFO)
h = logging.StreamHandler()
h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(h)

load_dotenv(".env.local")

# ----------------------------------------------------------
# Paths & Data
# ----------------------------------------------------------
BASE = Path(__file__).resolve().parent
CATALOG_PATH = BASE / "shared-data" / "catalog.json"
RECIPES_PATH = BASE / "shared-data" / "recipes.json"
ORDERS_DIR = BASE / "orders"
ORDERS_DIR.mkdir(parents=True, exist_ok=True)

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

CATALOG = load_json(CATALOG_PATH)
RECIPES = load_json(RECIPES_PATH)

# Create lookup maps
CATALOG_NAME_MAP = {item["name"].lower(): item for item in CATALOG}
CATALOG_ID_MAP = {item["id"]: item for item in CATALOG}
CATALOG_NAMES_LIST = list(CATALOG_NAME_MAP.keys())


def fuzzy_find_item(name: str):
    name = name.lower().strip()

    # 1. Exact match
    if name in CATALOG_NAME_MAP:
        return CATALOG_NAME_MAP[name]

    # 2. Fuzzy match
    match = get_close_matches(name, CATALOG_NAMES_LIST, n=1, cutoff=0.4)
    if match:
        return CATALOG_NAME_MAP[match[0]]

    return None


def get_catalog_item_by_id(item_id: str):
    return CATALOG_ID_MAP.get(item_id, None)

# ----------------------------------------------------------
# User / Cart State
# ----------------------------------------------------------
@dataclass
class CartState:
    customer_name: Optional[str] = None
    cart: Dict[str, Dict[str, Any]] = None   

    def __post_init__(self):
        if self.cart is None:
            self.cart = {}

    def add_item(self, item_name: str, quantity: int, price: float):
        key = item_name.lower()

        if key in self.cart:
            # Merge quantities
            self.cart[key]["quantity"] += quantity
            self.cart[key]["total_price"] = self.cart[key]["quantity"] * price
        else:
            self.cart[key] = {
                "name": item_name,
                "quantity": quantity,
                "unit_price": price,
                "total_price": quantity * price
            }

    def order_total(self):
        return sum(i["total_price"] for i in self.cart.values())

# ----------------------------------------------------------
# Tools
# ----------------------------------------------------------
class UD:
    pass

def save_order_to_file(cart_state: CartState) -> str:
    order_data = {
        "customer_name": cart_state.customer_name,
        "items": list(cart_state.cart.values()),
        "order_total": cart_state.order_total(),
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }
    filename = f"order_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.json"
    filepath = ORDERS_DIR / filename
    with open(filepath, "w") as f:
        json.dump(order_data, f, indent=2)
    return filename

@function_tool
async def set_customer_name(ctx: RunContext, name: str) -> str:
    userdata: UD = ctx.userdata
    userdata.cart_state.customer_name = name
    return f"Hello {name}! What would you like to order today?"

@function_tool
async def add_to_cart(ctx: RunContext, item_name: str, quantity: int = 1) -> str:
    userdata: UD = ctx.userdata
    name = item_name.lower().strip()

    # ------------------------------
    # Handle recipe orders
    # ------------------------------
    if name in RECIPES:
        added_items = []
        for item_id in RECIPES[name]:
            item = get_catalog_item_by_id(item_id)
            if item:
                userdata.cart_state.add_item(item["name"], 1, item["price"])
                added_items.append(item["name"])
        return f"Added ingredients for {item_name}: {', '.join(added_items)}."

    # ------------------------------
    # Handle single item with fuzzy matching
    # ------------------------------
    item = fuzzy_find_item(name)
    if item:
        userdata.cart_state.add_item(item["name"], quantity, item["price"])
        return f"Added {quantity} x {item['name']} to your cart."

    return f"Sorry, I couldn't find '{item_name}' in the catalog."

@function_tool
async def show_cart(ctx: RunContext) -> str:
    userdata: UD = ctx.userdata
    if not userdata.cart_state.cart:
        return "Your cart is empty."

    lines = [
        f"{i['quantity']} x {i['name']} @ {i['unit_price']} = {i['total_price']}"
        for i in userdata.cart_state.cart.values()
    ]
    return "Your cart:\n" + "\n".join(lines) + f"\nTotal: {userdata.cart_state.order_total()}"

@function_tool
async def place_order(ctx: RunContext) -> str:
    userdata: UD = ctx.userdata
    if not userdata.cart_state.cart:
        return "Your cart is empty. Cannot place an order."
    filename = save_order_to_file(userdata.cart_state)
    return f"Order placed successfully! Saved as {filename}"

# ----------------------------------------------------------
# Agent
# ----------------------------------------------------------
class QuickCartAgent(Agent):
    def __init__(self):
        instructions = """
You are QuickCartAI — a friendly food and grocery ordering assistant.
Ask for the customer name, then accept grocery orders and recipes.
Use tools to add items, show cart, and place orders.
Always be short, friendly, and conversational.
"""
        super().__init__(
            instructions=instructions,
            tools=[set_customer_name, add_to_cart, show_cart, place_order]
        )

# ----------------------------------------------------------
# Entrypoint
# ----------------------------------------------------------
def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    userdata = UD()
    userdata.cart_state = CartState()

    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=murf.TTS(
            voice="en-US-matthew",
            style="Promo",
            text_pacing=True
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata.get("vad"),
        userdata=userdata,
        preemptive_generation=True,
    )

    userdata.agent_session = session
    await ctx.connect()

    await session.start(
        agent=QuickCartAgent(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC()
        ),
    )

    await session.say(
        "Hello! I'm QuickCartAI. May I have your name?"
    )

    await session.run()

# ----------------------------------------------------------
# Run
# ----------------------------------------------------------
if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm)
    )
