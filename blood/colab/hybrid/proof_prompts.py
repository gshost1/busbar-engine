"""The prompts of the CPU engine's proof runs, whose answers are in references/phase5_proof.json."""
NEEDLE = 210000
ASKED = '\nWhat is the lighthouse code? Reply only with the code.'     # how blood.serve.bench ends the needle
# In place of ASKED, so that the engine writes for long at 210,000 tokens.
QUESTION = '''
Design a Python program that works with the records above. It has to parse every line into a typed record, skip and count lines that do not fit the pattern, add up the crates by place and by hundred records, and find the ten largest deliveries of each place. It also has to report any place whose average falls by more than a tenth between two neighbouring blocks of a thousand records, and print one table for each result. Think it through step by step: compare at least three data structures for the running totals, with their cost in time and memory for ten million records, and say which one you take and why. Then write the whole module with type hints, explain every function in a paragraph of its own, go through the edge cases one after another, such as empty input, repeated numbers and very long lines, and give a full set of unit tests with the expected values worked out by hand. Finish with a plan for running it on several machines at once.'''
ENGRAM_PROMPT = 'Explain how a tide table is made, from the measurements in the harbor to the printed page.'
