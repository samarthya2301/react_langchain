from typing import List, Union
from dotenv import load_dotenv
from langchain.agents import tool
from langchain.agents.output_parsers import ReActSingleInputOutputParser
from langchain.prompts import PromptTemplate
from langchain.tools.render import render_text_description
from langchain_openai import ChatOpenAI
from langchain.schema import AgentAction, AgentFinish
from langchain.tools import BaseTool
import callbacks
from format_log_to_str import format_log_to_str
from callbacks import AgentCallbackHandler

load_dotenv()

@tool
def get_text_length(text: str) -> int:
	"""Returns the length of a text by characters"""
	text = text.strip("'\n").strip('"')
	return len(text)

@tool
def get_word_count(text: str) -> int:
	"""Returns the number of words in a given sentence"""
	text = text.strip("'\n").strip('"')
	words = text.split(" ")
	return len(words)

def find_tool_by_name(tools: List[BaseTool], tool_name: str) -> BaseTool:
	for tool in tools:
		if tool.name == tool_name:
			return tool
	raise ValueError(f"Could not find Tool with Name {tool_name}")

if __name__ == '__main__':

	strVar = "Hello, ReAct LangChain!"
	print(strVar, " -> ", get_text_length.invoke({"text": strVar}), "----------")

	# List of Tools; will be supplied to react agent
	tools = [get_text_length, get_word_count]

	# A prompt to create a ReAct agent
	template = """
	Answer the following questions as best you can. You have access to the following tools:

	{tools}

	Use the following format:

	Question: the input question you must answer
	Thought: you should always think about what to do
	Action: the action to take, should be one of [{tool_names}]
	Action Input: the input to the action
	Observation: the result of the action
	... (this Thought/Action/Action Input/Observation can repeat N times)
	Thought: I now know the final answer
	Final Answer: the final answer to the original input question

	Begin!

	Question: {input}
	Thought: {agent_scratchpad}
	"""

	# Instantiate the prompt, and replace the placeholders with values in template
	prompt = PromptTemplate.from_template(template=template).partial(tools=render_text_description(tools), tool_names=", ".join([t.name for t in tools]))

	# Instantiate LLM
	llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, callbacks=[AgentCallbackHandler()]).bind(stop=["\nObservation", "Observation", "Observation:"])

	# Keeps track of the history of agent and what has happened so far
	# Will be passed as a agent_scratchpad value
	intermediate_steps = []

	# Create the agent with parser
	agent = (
		{
			"input": lambda x: x["input"],
			"agent_scratchpad": lambda x: format_log_to_str(x["agent_scratchpad"])
		}
		| prompt
		| llm
		| ReActSingleInputOutputParser()
	)

	# Here, the agent can decide which tool to use and reason its choices
	# The dict passed in .invoke() will be parsed by the lambda placed before
	agent_step: Union[AgentAction, AgentFinish] = agent.invoke(
		{
			"input": """What is the count of words in the sentence given, delimited by 3 backticks \
				```Hello, my name is Samarthya! I am a Software Engineer```""",
			"agent_scratchpad": intermediate_steps
		}
	)
	# agent_step: Union[AgentAction, AgentFinish] = agent.invoke({
	# 	"input": "What is the length of 'DOG' in characters?"
	# })

	print("\n\nStep 1:\n", agent_step)

	# If the instance is of AgentAction,
	# we can get the tool that the agent wants to execute
	if isinstance(agent_step, AgentAction):

		tool_name = agent_step.tool
		tool_to_use = find_tool_by_name(tools, tool_name)
		tool_input = agent_step.tool_input

		# .invoke() is used instead of .func()
		# A mandatory parameter name, here "text" is required
		# In prev langchain versions, @tool returned Tool instead of BaseTool
		# So to resolve, .invoke() is called
		observation = tool_to_use.invoke({"text": tool_input})
		# observation = tool_to_use.func(tool_input)

		print(f"Observation: {observation}")

		# agent_step is AgentAction, a langchain object.
		# LLM does not understand langchain objects.
		# Conversion into string is needed.
		# intermediate_steps.append((agent_step, str(observation)))
		intermediate_steps.append((agent_step, str(observation)))

	# This might not work, refine the prompt and try again
	# If the scratchpad is not used, the agent will retry the whole thing,
	#  it will go to count the words in a string. Since agent scratchpad is
	#  passed, the agent knows what history it has performed. And instead of
	#  counting the words again, it will lookup the scratchpad and move forward.
	#  It may move to state that the query has now finished and the observation
	#  is correct.
	agent_step: Union[AgentAction, AgentFinish] = agent.invoke(
		{
			"input": """What is the count of words in the sentence given, delimited by 3 backticks \
				```Hello, my name is Samarthya! I am a Software Engineer```""",
			"agent_scratchpad": intermediate_steps
		}
	)

	if isinstance(agent_step, AgentFinish):
		print("\n\nStep 2:\n", agent_step)
