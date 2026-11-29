## Design and Implementation of a Multidocument Retrieval Agent Using LlamaIndex
###NAME: KAYUM AASIF S

###REG NO: 212225230136
### AIM:
To design and implement a multidocument retrieval agent using LlamaIndex to extract and synthesize information from multiple research articles, and to evaluate its performance by testing it with diverse queries, analyzing its ability to deliver concise, relevant, and accurate responses.

### PROBLEM STATEMENT:
Extracting specific, nuanced information from a collection of dense academic papers is a slow and inefficient manual process. Standard search tools rely on exact keywords and fail to understand the conceptual context of a user's question. This program aims to build an AI agent that can intelligently query multiple documents to synthesize precise answers to complex questions.
### DESIGN STEPS:

#### STEP 1:
Load PDF documents and create specialized search and summary tools for each paper.
#### STEP 2:
Initialize an AI agent with an OpenAI model, giving it access to all the created tools.
#### STEP 3:
Query the agent with a specific question about one paper to get a detailed answer from its content.
### PROGRAM:
```
from helper import get_openai_api_key
OPENAI_API_KEY = get_openai_api_key()
import nest_asyncio
nest_asyncio.apply()
urls = [
    "https://openreview.net/attachment?id=mu17VSX8q9&name=pdf",
    "https://openreview.net/attachment?id=9ydYaIe1Qj&name=pdf",
    "https://openreview.net/attachment?id=K83orsg2X9&name=pdf",
]

papers = [
    "28312_Reward_Redistribution_fo.pdf",
    "28435_The_Axiomatic_Value_of_R.pdf",
    "28445_The_Power_of_Power_Law_A.pdf",
]
from utils import get_doc_tools
from pathlib import Path

paper_to_tools_dict = {}
for paper in papers:
    print(f"Getting tools for paper: {paper}")
    vector_tool, summary_tool = get_doc_tools(paper, Path(paper).stem)
    paper_to_tools_dict[paper] = [vector_tool, summary_tool]
initial_tools = [t for paper in papers for t in paper_to_tools_dict[paper]]
from llama_index.llms.openai import OpenAI

llm = OpenAI(model="gpt-3.5-turbo")
len(initial_tools)
from llama_index.core.agent import FunctionCallingAgentWorker
from llama_index.core.agent import AgentRunner

agent_worker = FunctionCallingAgentWorker.from_tools(
    initial_tools, 
    llm=llm, 
    verbose=True
)
agent = AgentRunner(agent_worker)
response = agent.query(
    "What is midtraining in the context of large language model training?, "
    "What is the typical relationship between the sizes of pretraining, midtraining, and target datasets?"
)
)
response = agent.query("Give me a summary of  midtraining")
print(str(response))

response = agent.query("Give me a summary of  natural language data follow")
print(str(response))

```
### OUTPUT:
<img width="1557" height="681" alt="image" src="https://github.com/user-attachments/assets/8c83210f-b502-4794-896f-5e8e1ddf791e" />
<img width="1517" height="622" alt="image" src="https://github.com/user-attachments/assets/a04ef9b1-e42c-4176-8232-a87cdd7e38b9" />
<img width="1553" height="377" alt="image" src="https://github.com/user-attachments/assets/3f5e6d92-513e-4b9b-b9f1-0ed7e3c5dd39" />


### RESULT:
The system successfully retrieves and synthesizes relevant information from multiple documents, providing concise and relevant answers to the user's query. Performance is evaluated based on the accuracy, relevance, and coherence of the responses.
