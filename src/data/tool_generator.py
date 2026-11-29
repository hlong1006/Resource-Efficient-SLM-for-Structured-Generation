from src.data.preprocessing import dumps, make_record
from src.validators.tool_validator import normalize_tools

def tool_record(query, tools, target, source):
    tools = normalize_tools(tools)
    return make_record('tool', dumps({'available_tools': tools, 'user_query': query}), dumps(target), source, tools=tools)

def synthetic_tools(count=100, seed=42):
    tools = [{'name': 'search_papers', 'description': 'Search research papers', 'parameters': {'query': 'string', 'year_from': 'integer', 'limit': 'integer'}}]
    for i in range(count):
        topic = f'Agent Memory experiment {seed}-{i}'
        if i % 5 == 0:
            query, target = f'Tìm bài báo về {topic}.', {'action': 'clarify', 'missing_fields': ['year_from', 'limit']}
        elif i % 5 == 1:
            query, target = f'Đặt khách sạn cho hội nghị {topic}.', {'action': 'no_tool'}
        else:
            query = f'Find {i % 9 + 1} papers about {topic} published from 2025.'
            target = {'action': 'tool_call', 'tool': 'search_papers', 'arguments': {'query': topic, 'year_from': 2025, 'limit': i % 9 + 1}}
        yield tool_record(query, tools, target, 'synthetic-tool')
