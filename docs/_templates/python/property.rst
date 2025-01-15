{% if obj.display %}
   {% if is_own_page %}
:html_theme.sidebar_secondary.remove:

:py:attr:`~{{ obj.id }}`
====================={{ "=" * obj.id | length }}

   {% endif %}
.. py:property:: {{ obj.id}}
   {% if obj.annotation %}
   :type: {{ obj.annotation }}
   {% endif %}
   {% for property in obj.properties %}
   :{{ property }}:
   {% endfor %}

   {% if obj.docstring %}
   {{ obj.docstring|indent(3) }}
   {% endif %}

{% endif %}

