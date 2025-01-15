{% if obj.display %}
   {% if is_own_page %}
:html_theme.sidebar_secondary.remove:

:py:meth:`~{{ obj.id }}`
================{{ "=" * obj.id | length }}

   {% endif %}
.. py:method:: {{obj.id }}({{ obj.args }})
   {% for (args, return_annotation) in obj.overloads %}
               {{ obj.id }}({{ args }}){% if return_annotation is not none %} -> {{ return_annotation }}{% endif %}
   {% endfor %}
   {% for property in obj.properties %}
   :{{ property.lower() }}:
   {% endfor %}

   {% if obj.docstring %}
   {{ obj.docstring|indent(3) }}
   {% endif %}
{% endif %}