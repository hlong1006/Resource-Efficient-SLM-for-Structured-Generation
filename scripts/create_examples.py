"""Create the three runnable input examples without changing notebooks."""
import json
from pathlib import Path
from src.data.json_generator import json_record
from src.data.sql_processor import sql_record
from src.data.tool_generator import tool_record

def main():
    schema = {'type': 'object', 'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}, 'university': {'type': 'string'}, 'major': {'type': 'string'}, 'skills': {'type': 'array', 'items': {'type': 'string'}}}, 'required': ['name', 'age', 'university', 'major', 'skills'], 'additionalProperties': False}
    examples = {
        'json': json_record('Nguyễn Văn A is a 21-year-old AI student at UET. His skills include Python, PyTorch and SQL.', schema, {'name': 'Nguyễn Văn A', 'age': 21, 'university': 'UET', 'major': 'AI', 'skills': ['Python', 'PyTorch', 'SQL']}, 'example'),
        'sql': sql_record('Find the names of AI students whose average course grade is greater than 8.', 'CREATE TABLE students(student_id INTEGER PRIMARY KEY, name TEXT, major TEXT); CREATE TABLE courses(course_id INTEGER PRIMARY KEY, course_name TEXT); CREATE TABLE enrollments(student_id INTEGER, course_id INTEGER, grade REAL);', "SELECT s.name FROM students AS s JOIN enrollments AS e ON s.student_id = e.student_id WHERE s.major = 'AI' GROUP BY s.student_id, s.name HAVING AVG(e.grade) > 8;", 'example'),
        'tool': tool_record('Find 5 papers about Agent Memory published from 2025.', [{'name': 'search_papers', 'description': 'Search research papers', 'parameters': {'query': 'string', 'year_from': 'integer', 'limit': 'integer'}}, {'name': 'get_paper_details', 'description': 'Get paper metadata', 'parameters': {'paper_id': 'string'}}], {'action': 'tool_call', 'tool': 'search_papers', 'arguments': {'query': 'Agent Memory', 'year_from': 2025, 'limit': 5}}, 'example')
    }
    Path('examples').mkdir(exist_ok=True)
    for name, row in examples.items():
        Path(f'examples/{name}.json').write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding='utf-8')
    for folder in ['data/raw', 'data/synthetic', 'data/processed', 'data/benchmark', 'checkpoints', 'results']:
        Path(folder).mkdir(parents=True, exist_ok=True)

if __name__ == '__main__':
    main()
