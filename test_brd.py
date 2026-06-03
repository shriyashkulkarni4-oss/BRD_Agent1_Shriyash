import asyncio
import os
import sys

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

from app.agents.orchestrator import run_pipeline

def main():
    print("Running pipeline...")
    result = run_pipeline("Create a simple login page with email and password", "Login Project")
    if result.get("error"):
        print("ERROR:", result["error"])
    else:
        print("Success! Workflow steps:")
        for step in result.get("workflow_steps", []):
            print(f"- {step.get('agent_name')}: {step.get('status')}")

if __name__ == "__main__":
    main()
