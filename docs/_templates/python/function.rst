{% if obj.display %}
   {% if is_own_page %}
{% set module_name = obj.id.rsplit(".", 1)[0] %}
.. py:currentmodule:: {{ module_name }}

:py:func:`.{{ obj.short_name }}`
======================{{ "=" * obj.short_name | length }}

   {% endif %}
.. py:function:: {{ obj.short_name }}{% if obj.type_params %}[{{ obj.type_params }}]{% endif %}({{ obj.args }}){% if obj.return_annotation is not none %} -> {{ obj.return_annotation }}{% endif %}
   
   :single-line-parameter-list:
   {% for (args, return_annotation) in obj.overloads %}
                 {%+ if is_own_page %}{{ obj.id }}{% else %}{{ obj.short_name }}{% endif %}({{ args }}){% if return_annotation is not none %} -> {{ return_annotation }}{% endif %}
   {% endfor %}
   {% for property in obj.properties %}
   :{{ property }}:
   {% endfor %}

   {% if obj.docstring %}

   {{ obj.docstring|indent(3) }}
   {% endif %}
{% endif %}