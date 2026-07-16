{% if obj.display %}
   {% if is_own_page %}  
:class:`~.{{ obj.short_name }}`
{{ "=" * obj.id | length }}{{ "=" * 100 }}

   {% endif %}
   {% set visible_children = obj.children | selectattr("display") | list %}
   {% set own_page_children = visible_children | selectattr("type", "in", own_page_types) | list %}
   {% if is_own_page and own_page_children %}
.. toctree::
   :hidden:

      {% for child in own_page_children %}
   {{ child.include_path }}
      {% endfor %}

   {% endif %}
.. py:{{ obj.type }}:: {% if is_own_page %}{{ obj.id }}{% else %}{{ obj.short_name }}{% endif %}{% if obj.type_params %}[{{ obj.type_params }}]{% endif %}{% if obj.args %}({{ obj.args }}){% endif %}
   
   :single-line-parameter-list:

   {% for (args, return_annotation) in obj.overloads %}
      {{ " " * (obj.type | length) }}   {{ obj.short_name }}{% if args %}({{ args }}){% endif %}

   {% endfor %}
   {% if obj.bases %}
      {% if "show-inheritance" in autoapi_options %}

   Bases: {% for base in obj.bases %}:class:`~.{{ base }}`{% if not loop.last %}, {% endif %}{% endfor %}
      {% endif %}

      {% if "show-inheritance-diagram" in autoapi_options and obj.bases != ["object"] %}
   .. autoapi-inheritance-diagram:: {{ obj.obj["full_name"] }}
      :parts: 1
         {% if "private-members" in autoapi_options %}
      :private-bases:

         {% endif %}
      {% endif %}
   {% endif %}
   {% if obj.docstring %}

   {{ obj.docstring | indent(3) }}
   {% endif %}
   {%- set visible_types = ["attribute", "property", "method", "class", "exception"] %}
   {%- set visible_children_public = visible_children | selectattr("is_private_member", "equalto", False) | list %}
   {%- set visible_children_private =
      visible_children
      | selectattr("is_private_member", "equalto", True)
      | selectattr("inherited", "equalto", False)
      | list %}
   {% macro render_summary(type, items) %}
         {%- set visible_items = items | selectattr("type", "equalto", type) | list %}
         {%- if visible_items %}
            {% set titles = {"property": "Properties", "class": "Classes"} %}

:class:`~.{{ obj.id }}` *{{ titles.get(type, (type | capitalize) ~ "s") }}*
{{ "-" * obj.id | length }}{{ "-" * 100 }}

.. autoapisummary::
   :signatures: none

            {% for item in visible_items %}
   {{ item.id }}
            {% endfor %}

        {% endif %}
   {% endmacro %}
   {%- if visible_children_public %}
      {%- for type in visible_types %}
{{- render_summary(type, visible_children_public) }}
      {%- endfor %}
   {%- endif %}
   {%- if visible_children %}
      {%- block render %}
      {%- set this_page_public_children = visible_children_public | rejectattr("type", "in", own_page_types) | list %}
      {%- set this_page_private_children = visible_children_private | rejectattr("type", "in", own_page_types) | list %}
      {%- if this_page_public_children or this_page_private_children %}
         {% macro render_sections(type, prefix, items) %}
            {%- set typed_items = items | selectattr("type", "equalto", type) | list %}
            {%- if typed_items %}
               {% set title = prefix ~ (type | capitalize) %}

*{{ title }} Reference*
{{ "^" * obj.id | length }}{{ "^" * 100 }}

               {% for item in typed_items %}

{{ item.render()}}
               {% endfor %}

            {% endif %}
         {% endmacro %}

         {% set module_name = obj.id.rsplit(".", 1)[0] %}
:class:`~.{{ obj.id }}` *References*
{{ "-" * obj.id | length }}{{ "-" * 100 }}

.. py:currentmodule:: {{ obj.id }}

         {# iterate and render this page children for each type #}
         {%- for type in visible_types %}
{{- render_sections(type, "", this_page_public_children) }}
         {%- endfor %}
         {%- for type in visible_types %}
{{- render_sections(type, "Private ", this_page_private_children) }}
         {%- endfor %}
      {%- endif %}
      {%- endblock %}
   {% endif %}
{% endif %}