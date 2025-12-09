import os
import re
import torch
import json
from typing import List, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

# Add parent directory to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from inference.agent_tools import AgentTools
from scripts.prepare_sft_data import SYSTEM_PROMPT  # Import the exact system prompt used in training

class StopOnToken(StoppingCriteria):
    def __init__(self, stop_token_ids: List[int]):
        self.stop_token_ids = stop_token_ids

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        # Check if the last generated tokens match the stop sequence
        # This is a simplified check; for multi-token stops it needs to be more robust
        for stop_id in self.stop_token_ids:
            if input_ids[0][-1] == stop_id:
                return True
        return False

from peft import PeftModel, PeftConfig

class InferenceEngine:
    def __init__(self, model_path: str, agent_tools: AgentTools, device="cuda", base_model_path=None):
        print(f"Loading Model from {model_path}...")
        
        # Check if it's a LoRA adapter
        is_adapter = os.path.exists(os.path.join(model_path, "adapter_config.json"))
        
        if is_adapter:
            print("Detected LoRA Adapter.")
            config = PeftConfig.from_pretrained(model_path)
            
            # Determine Base Model Path
            # Priority: Argument > Env Var > Config
            real_base_model_path = base_model_path or os.getenv("BASE_MODEL_PATH") or config.base_model_name_or_path
            print(f"Loading Base Model: {real_base_model_path}")
            
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(real_base_model_path, trust_remote_code=True)
                self.model = AutoModelForCausalLM.from_pretrained(real_base_model_path, trust_remote_code=True, device_map=device)
                
                print(f"Loading Adapter from {model_path}...")
                self.model = PeftModel.from_pretrained(self.model, model_path)
            except OSError:
                print(f"Error: Base model path '{real_base_model_path}' not found.")
                print("Please set BASE_MODEL_PATH in .env or provide it in the UI.")
                raise
        else:
            # Full Model
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, device_map=device)

        self.model.eval()
        self.device = device
        self.tools = agent_tools
        
        self.history = [] 
        self.current_case_no = None
        
        self.stop_words = ["</call_tool>", "<utterance>"] 
        
    def reset_session(self, case_no: str, record_no: str):
        """Start a new conversation session for a specific case."""
        self.current_case_no = case_no
        self.tools.load_case_memory(case_no, record_no)
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        print(f"Session reset for Case {case_no}. Memory loaded.")

    def chat(self, user_input: str):
        """
        Main interaction loop:
        1. User Input -> Model -> (Thought + Call Tool)
        2. If Tool Call -> Execute -> Model -> (Tool Output + Decision + Utterance)
        3. Return Utterance
        """
        # 1. Append User Input
        self.history.append({"role": "user", "content": user_input})
        return self.run_turn()

    def run_turn(self):
        """
        Executes a turn based on the current history.
        Generates Observation -> Tool Call -> Tool Output -> Decision -> Utterance.
        Returns the final Utterance.
        """
        # 2. Generate Phase 1 (Observation & Tool Call)
        full_response = self._generate_response()
        
        # 3. Check for Tool Call
        tool_call_match = re.search(r"<call_tool name=\"(.*?)\">(.*?)</call_tool>", full_response, re.DOTALL)
        
        if tool_call_match:
            tool_name = tool_call_match.group(1)
            tool_args = tool_call_match.group(2)
            print(f"*** Tool Call Detected: {tool_name}({tool_args}) ***")
            
            # Execute Tool
            tool_result = self._execute_tool(tool_name, tool_args)
            
            # Append Tool Output to History
            partial_content = full_response + f"\n<tool_output>{tool_result}</tool_output>"
            
            # Update history with the partial content + tool output
            # We append it as an assistant message (or update the last one if we were streaming, but here we append)
            # Actually, since _generate_response used the history *before* this response, 
            # we should append this as a NEW assistant message? 
            # No, standard chat format expects User -> Assistant.
            # So we should append this as the Assistant's message.
            self.history.append({"role": "assistant", "content": partial_content})
            
            # 4. Generate Phase 2 (Decision & Utterance)
            # We continue generation from the tool output.
            final_response_part = self._generate_response(continue_generation=True)
            full_content = partial_content + final_response_part
            
            # Update the history with the COMPLETE turn
            self.history[-1]["content"] = full_content
            
            return self._extract_utterance(full_content)
            
        else:
            # No tool call, just normal response
            self.history.append({"role": "assistant", "content": full_response})
            return self._extract_utterance(full_response)

    def _generate_response(self, continue_generation=False):
        """
        Generates text from the model.
        If continue_generation is True, it implies we are continuing the last assistant message.
        """
        # Build Prompt
        # Using apply_chat_template
        text_input = self.tokenizer.apply_chat_template(
            self.history, 
            tokenize=False, 
            add_generation_prompt=not continue_generation
        )
        
        inputs = self.tokenizer([text_input], return_tensors="pt").to(self.device)
        
        # Generate
        # We stop at </call_tool> or <utterance> end
        # Since we don't have a custom streamer, we generate a chunk and check.
        # For this demo, we'll let it generate max tokens and post-process.
        # In production, use a Streamer or custom StoppingCriteria.
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                # stop_strings=self.stop_words, # Requires transformers >= 4.39
                # tokenizer=self.tokenizer
            )
            
        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        return response_text

    def _execute_tool(self, name, args):
        try:
            if name == "lookup_profile":
                return self.tools.lookup_profile(args.strip())
            elif name == "check_policy":
                return self.tools.check_policy(args.strip())
            elif name == "calculate_plan":
                return "Plan calculation not implemented in demo."
            else:
                return f"Error: Unknown tool {name}"
        except Exception as e:
            return f"Error executing tool: {e}"

    def _extract_utterance(self, text):
        """Extracts the content within <utterance> tags."""
        match = re.search(r"<utterance>(.*?)</utterance>", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return text # Fallback: return raw text if tags missing
