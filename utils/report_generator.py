from typing import Dict, Any, Optional
from datetime import datetime
import json
from pathlib import Path
from jinja2 import Template

class ReportGenerator:
    """Generate analysis reports in multiple formats"""
    
    def __init__(self):
        self.template_html = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>EcoCloud Report</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            color: #333;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 10px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        .content {
            padding: 40px;
        }
        .section {
            margin-bottom: 40px;
        }
        .section-title {
            font-size: 1.8em;
            color: #667eea;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
            margin-bottom: 20px;
        }
        .metric {
            background: #f5f5f5;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 15px;
            border-left: 4px solid #667eea;
        }
        .metric-label {
            font-weight: bold;
            color: #666;
            font-size: 0.9em;
            text-transform: uppercase;
        }
        .metric-value {
            font-size: 2em;
            color: #667eea;
            margin-top: 5px;
        }
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }
        .severity-excellent { color: #27ae60; }
        .severity-good { color: #2ecc71; }
        .severity-acceptable { color: #f39c12; }
        .severity-poor { color: #e74c3c; }
        .severity-critical { color: #c0392b; }
        .suggestion {
            background: #fff9e6;
            border-left: 4px solid #f39c12;
            padding: 15px;
            margin-bottom: 10px;
            border-radius: 4px;
        }
        .suggestion-title {
            font-weight: bold;
            color: #f39c12;
        }
        .code-block {
            background: #2d2d2d;
            color: #f8f8f2;
            padding: 15px;
            border-radius: 4px;
            overflow-x: auto;
            font-family: 'Courier New', monospace;
            font-size: 0.9em;
            margin-top: 10px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th {
            background: #667eea;
            color: white;
            font-weight: bold;
        }
        tr:hover {
            background: #f5f5f5;
        }
        .footer {
            background: #f5f5f5;
            padding: 20px;
            text-align: center;
            color: #666;
            font-size: 0.9em;
        }
        @media (max-width: 768px) {
            .container { margin: 10px; }
            .content { padding: 20px; }
            .metrics-grid { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🌱 EcoCloud Report</h1>
            <p>Carbon Footprint Analysis for Sustainable Code</p>
        </div>
        
        <div class="content">
            <!-- Executive Summary -->
            <div class="section">
                <h2 class="section-title">Executive Summary</h2>
                <div class="metrics-grid">
                    <div class="metric">
                        <div class="metric-label">Carbon Footprint</div>
                        <div class="metric-value">{{ carbon_kg }} kg CO2</div>
                    </div>
                    <div class="metric">
                        <div class="metric-label">Energy Consumption</div>
                        <div class="metric-value">{{ energy_kwh }} kWh</div>
                    </div>
                    <div class="metric">
                        <div class="metric-label">Severity Level</div>
                        <div class="metric-value severity-{{ severity }}">{{ severity|upper }}</div>
                    </div>
                    <div class="metric">
                        <div class="metric-label">Efficiency Score</div>
                        <div class="metric-value">{{ efficiency_score }}/100</div>
                    </div>
                </div>
            </div>
            
            <!-- Code Metrics -->
            <div class="section">
                <h2 class="section-title">Code Metrics</h2>
                <div class="metrics-grid">
                    <div class="metric">
                        <div class="metric-label">Lines of Code</div>
                        <div class="metric-value">{{ lines_of_code }}</div>
                    </div>
                    <div class="metric">
                        <div class="metric-label">Cyclomatic Complexity</div>
                        <div class="metric-value">{{ cyclomatic_complexity }}</div>
                    </div>
                    <div class="metric">
                        <div class="metric-label">Nested Loops</div>
                        <div class="metric-value">{{ nested_loops }}</div>
                    </div>
                    <div class="metric">
                        <div class="metric-label">Function Calls</div>
                        <div class="metric-value">{{ function_calls }}</div>
                    </div>
                </div>
            </div>
            
            <!-- Environmental Impact -->
            <div class="section">
                <h2 class="section-title">Environmental Impact</h2>
                <table>
                    <tr>
                        <th>Impact Measure</th>
                        <th>Value</th>
                        <th>Interpretation</th>
                    </tr>
                    <tr>
                        <td>CO2 Emissions</td>
                        <td>{{ carbon_kg }} kg</td>
                        <td>Equivalent to {{ car_miles }} miles of car driving</td>
                    </tr>
                    <tr>
                        <td>Tree Equivalent</td>
                        <td>{{ trees }} trees/year</td>
                        <td>Trees needed to offset emissions annually</td>
                    </tr>
                    <tr>
                        <td>Water Usage</td>
                        <td>{{ water_liters }} liters</td>
                        <td>Water consumed in power generation</td>
                    </tr>
                    <tr>
                        <td>E-waste</td>
                        <td>{{ ewaste_grams }} grams</td>
                        <td>Electronic waste from hardware degradation</td>
                    </tr>
                </table>
            </div>
            
            <!-- Detected Patterns -->
            <div class="section">
                <h2 class="section-title">Detected Code Patterns</h2>
                {% if patterns %}
                    <table>
                        <tr>
                            <th>Pattern</th>
                            <th>Description</th>
                            <th>Impact Multiplier</th>
                        </tr>
                        {% for pattern, info in patterns.items() %}
                        <tr>
                            <td><strong>{{ pattern }}</strong></td>
                            <td>{{ info.description }}</td>
                            <td>{{ info.multiplier }}x</td>
                        </tr>
                        {% endfor %}
                    </table>
                {% else %}
                    <p>No inefficient patterns detected. Great job! 🎉</p>
                {% endif %}
            </div>
            
            <!-- Optimization Recommendations -->
            <div class="section">
                <h2 class="section-title">Optimization Recommendations</h2>
                {% if suggestions %}
                    {% for suggestion in suggestions %}
                    <div class="suggestion">
                        <div class="suggestion-title">
                            {{ suggestion.pattern }}: {{ suggestion.optimization }}
                        </div>
                        <p><strong>Issue:</strong> {{ suggestion.issue }}</p>
                        <p><strong>Solution:</strong> {{ suggestion.solution }}</p>
                        <p><strong>Potential Reduction:</strong> {{ suggestion.potential_reduction }}</p>
                        <p><strong>Effort:</strong> {{ suggestion.implementation_effort }}</p>
                    </div>
                    {% endfor %}
                {% else %}
                    <p>Your code is already optimized! ✨</p>
                {% endif %}
            </div>
            
            <!-- Report Metadata -->
            <div class="footer">
                <p>Report generated on {{ timestamp }}</p>
                <p>Analysis Language: {{ language }} | Hash: {{ code_hash }}</p>
                <p>EcoCloud v1.0 | Sustainable Computing Initiative</p>
            </div>
        </div>
    </div>
</body>
</html>
"""
    
    def generate_html(self, analysis_result: Dict[str, Any]) -> str:
        """
        Generate HTML report
        
        Args:
            analysis_result: Analysis result dictionary
        
        Returns:
            HTML string
        """
        template = Template(self.template_html)
        
        # Prepare context
        context = {
            'timestamp': analysis_result['timestamp'],
            'code_hash': analysis_result['code_hash'],
            'language': analysis_result['language'],
            'lines_of_code': analysis_result['lines_of_code'],
            'carbon_kg': round(analysis_result['carbon_footprint']['carbon_kg'], 4),
            'energy_kwh': round(analysis_result['carbon_footprint']['energy_kwh'], 4),
            'water_liters': round(analysis_result['carbon_footprint']['water_liters'], 2),
            'ewaste_grams': round(analysis_result['carbon_footprint']['ewaste_grams'], 2),
            'severity': analysis_result['severity'],
            'efficiency_score': round(analysis_result['efficiency_score'], 1),
            'cyclomatic_complexity': analysis_result['metrics']['cyclomatic_complexity'],
            'nested_loops': analysis_result['metrics']['nested_loops_count'],
            'function_calls': analysis_result['metrics']['function_calls_count'],
            'patterns': analysis_result['patterns'],
            'suggestions': analysis_result['optimization_suggestions'][:5],
            'car_miles': round(analysis_result['environmental_impact']['equivalent_car_miles'], 2),
            'trees': round(analysis_result['environmental_impact']['equivalent_trees_per_year'], 2),
        }
        
        return template.render(context)
    
    def generate_json(self, analysis_result: Dict[str, Any]) -> str:
        """Generate JSON report"""
        return json.dumps(analysis_result, indent=2, default=str)
    
    def generate_text(self, analysis_result: Dict[str, Any]) -> str:
        """Generate plain text report"""
        lines = [
            "=" * 80,
            "EcoCloud - Code Carbon Footprint Analysis Report",
            "=" * 80,
            "",
            f"Timestamp: {analysis_result['timestamp']}",
            f"Code Hash: {analysis_result['code_hash']}",
            f"Language: {analysis_result['language']}",
            "",
            "--- EXECUTIVE SUMMARY ---",
            f"Lines of Code: {analysis_result['lines_of_code']}",
            f"Carbon Footprint: {analysis_result['carbon_footprint']['carbon_kg']:.4f} kg CO2",
            f"Energy Consumption: {analysis_result['carbon_footprint']['energy_kwh']:.4f} kWh",
            f"Severity Level: {analysis_result['severity'].upper()}",
            f"Efficiency Score: {analysis_result['efficiency_score']:.1f}/100",
            "",
            "--- CODE METRICS ---",
            f"Cyclomatic Complexity: {analysis_result['metrics']['cyclomatic_complexity']}",
            f"Nested Loops: {analysis_result['metrics']['nested_loops_count']}",
            f"Function Calls: {analysis_result['metrics']['function_calls_count']}",
            f"File Operations: {analysis_result['metrics']['file_operations']}",
            "",
            "--- ENVIRONMENTAL IMPACT ---",
            f"CO2 Equivalent: {analysis_result['environmental_impact']['equivalent_car_miles']:.2f} car miles",
            f"Tree Equivalent: {analysis_result['environmental_impact']['equivalent_trees_per_year']:.2f} trees/year",
            f"Water Usage: {analysis_result['environmental_impact']['water_liters']:.2f} liters",
            f"E-waste: {analysis_result['environmental_impact']['ewaste_grams']:.2f} grams",
            "",
        ]
        
        if analysis_result['patterns']:
            lines.extend([
                "--- DETECTED PATTERNS ---",
                *[f"  • {p}: {analysis_result['patterns'][p]['description']}"
                  for p in analysis_result['patterns']],
                "",
            ])
        
        if analysis_result['optimization_suggestions']:
            lines.extend([
                "--- TOP OPTIMIZATION SUGGESTIONS ---",
                *[f"  {i+1}. {s['optimization'].upper()}: {s['solution']}"
                  for i, s in enumerate(analysis_result['optimization_suggestions'][:5])],
                "",
            ])
        
        lines.extend([
            "=" * 80,
            "Report generated by EcoCloud",
            "=" * 80,
        ])
        
        return "\n".join(lines)
    
    def save_report(self, analysis_result: Dict[str, Any],
                   output_path: Path, format: str = 'html'):
        """
        Save report to file
        
        Args:
            analysis_result: Analysis result
            output_path: Output file path
            format: Report format ('html', 'json', 'text')
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'html':
            content = self.generate_html(analysis_result)
            output_path = output_path.with_suffix('.html')
        elif format == 'json':
            content = self.generate_json(analysis_result)
            output_path = output_path.with_suffix('.json')
        else:  # text
            content = self.generate_text(analysis_result)
            output_path = output_path.with_suffix('.txt')
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return output_path