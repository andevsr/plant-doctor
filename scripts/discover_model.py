import asyncio

from app.llm import list_model_ids, pick_gemma4


async def main() -> None:
    ids = await list_model_ids()

    print("All available models:")
    for i in ids:
        print(f"  - {i}")
    print()

    candidates = pick_gemma4(ids)
    if len(candidates) == 1:
        print(f"✅ Chosen Gemma 4 model id: {candidates[0]}")
    elif candidates:
        print(f"⚠️  Multiple gemma-4 candidates found, please confirm which: {candidates}")
    else:
        print("❌ No gemma-4 model found. STOP and provide the exact model id.")


if __name__ == "__main__":
    asyncio.run(main())
