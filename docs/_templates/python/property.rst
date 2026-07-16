{% if obj.display %}
   {% if is_own_page %}
:html_theme.sidebar_secondary.remove:
{% set module_name = obj.id.rsplit(".", 1)[0] %}
.. py:currentmodule:: {{ module_name }}

:py:attr:`~{{ obj.id }}`
====================={{ "=" * obj.id | length }}

   {% endif %}
.. py:property:: {{ obj.short_name }}
   
   {% if obj.annotation is not none %}
   :type: {{ obj.annotation }}
   {% endif %}
   {% for property in obj.properties %}
   :{{ property }}:
   {% endfor %}

   {% if obj.docstring %}

   {{ obj.docstring | indent(3) }}
   {% endif %}
{% endif %}